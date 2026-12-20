"""Two-KC XES assessments. Learn the observation model, preserve solo KT practice."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import t

from construct_audit.dialogue import save
from construct_audit.milestones import emission, update
from construct_audit.signals import Plain, boundary, sha

from .calendar_kt import marginal


def annotation(rows):
    """Collect metadata only. Partial lists at chunk boundaries must be exact prefixes."""
    result = {}
    for row in rows:
        seq = []
        for q, k, flag in zip(
            row["questions"], row["concepts"], row["is_repeat"], strict=True
        ):
            if not q.isdigit() or not k.isdigit():
                continue
            if flag == "0":
                seq.append((q, [int(k)]))
            elif flag == "1" and seq and seq[-1][0] == q:
                seq[-1][1].append(int(k))
        for q, skills in seq:
            key = int(q)
            prev = result.get(key, ())
            short, long = sorted((prev, tuple(skills)), key=len)
            if short != long[: len(short)]:
                raise ValueError("Inconsistent item tags")
            result[key] = long
    return result


def weights(x, y):
    return np.stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y), axis=-1)


def expected(e, x, y):
    return np.sum(weights(x, y) * e, axis=-1)


def effects(e, x, y):
    a, b, c, d = e
    return (b - a) * (1 - y) + (d - c) * y, (c - a) * (1 - x) + (d - b) * x


def estimate(train, kind):
    """Conditional Bernoulli table on the two latent states. The training item rate
    is an offset. The first 40 answers control for overall learner performance.
    """
    x, y, rate, ability, label = train[:, :5].T
    mat = weights(x, y)
    offset = logit(rate)
    if kind == "primary":
        basis = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    elif kind == "additive":
        basis = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    elif kind == "both":
        basis = np.eye(4)
    else:
        raise ValueError(kind)

    def objective(theta):
        eta = (offset + theta[-1] * ability)[:, None] + basis @ theta[:-1]
        # Work on the probability scale for the hidden-state mixture.
        table = expit(eta)
        u = np.where(label[:, None] == 1, table, expit(-eta))
        prob = (mat * u).sum(axis=1)
        grad = mat * table * (1 - table) * ((1 - 2 * label) / prob)[:, None]
        return -np.log(prob).mean(), np.r_[
            grad.mean(axis=0) @ basis, np.mean(grad.sum(axis=1) * ability)
        ]

    def order(theta):
        a, b, c, d = basis @ theta[:-1]
        if kind == "additive":
            return np.array([b - a, c - a])
        return (
            np.array([b - a, c - a, d - b, d - c])
            if kind == "both"
            else np.array([b - a])
        )

    fit = minimize(
        objective,
        np.zeros(basis.shape[1] + 1),
        jac=True,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": order}],
        options={"ftol": 1.0e-12},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.r_[basis @ fit.x[:-1], fit.x[-1]]


def table(params, rate, ability):
    return expit(
        (logit(np.asarray(rate)) + params[-1] * np.asarray(ability))[..., None]
        + params[:4]
    )


def prefix(s, m, items):
    first = boundary(s, 40)
    avg = sum(y for _, _, _, y in s[:first]) / first
    group = sum(avg > u for u in items["strata"])
    return {k: m["pi"][group] for k in items["kc"]}, avg, first


def observations(s, index, m, items, pairs):
    p, avg, first = prefix(s, m, items)
    for _, group in groupby(s[first:], lambda a: a[0]):
        entries = list(group)
        for _, q, k, y in entries:
            if q in pairs:
                left, right = pairs[q]
                assert left == k
                yield (p[k], p[right], items["rate"][index[q]], avg, y, q)
        for _, q, k, y in entries:
            if q in index:
                p[k] = update(m, index[q], p[k], y)


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    margin = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"delta": d.mean(), "low": d.mean() - margin, "high": d.mean() + margin}


def validation(records, models, part):
    arr = np.array([row for rows in records for row in rows])
    x, y, r, g, label, q = arr.T
    person = np.repeat(np.arange(len(records)), list(map(len, records)))

    def macro(z):
        return np.bincount(person, weights=z) / np.bincount(person)

    result = []
    for name in ("primary", "additive", "both"):
        pred = expected(table(models[name], r, g), x, y)
        loss = (label - pred) ** 2
        if name == "primary":
            ref = macro(loss)
        result.append(
            dict(
                split=part,
                model=name,
                students=len(records),
                events=len(arr),
                brier=loss.mean(),
                macro=macro(loss).mean(),
                **paired(macro(loss), ref),
            )
        )
    # Exact average loss over a random reassignment of secondary beliefs
    # among students facing the identical item. No refitting or test labels as inputs.
    e = table(models["both"], r, g)
    base = expected(e, x, np.zeros_like(x)) - label
    slope = expected(e, x, np.ones_like(x)) - label - base
    idx = q.astype(int)

    def pool(a):
        return np.bincount(idx, weights=a)[idx] / np.bincount(idx)[idx]

    broken = base**2 + 2 * base * slope * pool(y) + slope**2 * pool(y**2)
    result.append(
        dict(
            split=part,
            model="shuffled_within_item",
            students=len(records),
            events=len(arr),
            brier=broken.mean(),
            macro=macro(broken).mean(),
            **paired(macro(broken), ref),
        )
    )
    return result


def job(s, index, m, items, pairs, pools):
    end = boundary(s, 150)
    p, avg, start = prefix(s, m, items)
    for _, q, k, y in s[start:end]:
        if q in index:
            p[k] = update(m, index[q], p[k], y)
    used = {q for _, q, k, y in s}
    # Keep the original scheduled test dates (including dates with only solo tests).
    times = sorted({ts for ts, q, k, y in s[end:] if q in index})
    tests = [
        (times.index(ts), *pairs[q], items["rate"][index[q]])
        for ts, q, k, y in s[end:]
        if q in pairs
    ]
    if not tests:
        return None
    skills = sorted({k for _, a, b, _ in tests for k in (a, b)})
    practice = {k: tuple(i for q, i in pools[k] if q not in used) for k in skills}
    return {k: p[k] for k in skills}, avg, practice, tests


def run(job, m, params, means, mode, tape, clock=None):
    """Practice is an ordinary single-skill KT action. No outcome observed from exams.
    The public planner uses pair-level training means, never hidden item rates.
    """
    start, avg, practice, tests = job
    p = dict(start)
    prior = dict(start)
    trans = m["T"][0]
    used = Counter()
    gain = 0.0
    direct = 0.0
    secondary = 0
    moves = []
    tasks = [
        (date, a, b, table(params, r, avg), means[a, b]) for date, a, b, r in tests
    ]
    for w in range(max(row[0] for row in tests) + 1):
        view = prior if mode == "static" else p
        values = Counter()
        active = [row for row in tasks if row[0] >= w]
        for date, a, b, hidden, coeff in active:
            e, primary = coeff
            if mode in ("nearest", "matched_nearest") and date != active[0][0]:
                continue
            dx, dy = effects(e, view[a], view[b])
            if mode == "primary":
                dx, dy = effects(primary, view[a], view[b])
            if mode == "matched_frozen":
                dx, dy = effects(e, start[a], start[b])
            if mode == "matched_equal":
                dx = dy = 1
            values[a] += dx * marginal(view[a], trans)
            if mode != "primary":
                values[b] += dy * marginal(view[b], trans)
        legal = sorted(
            k for k, v in values.items() if v > 0 and used[k] < len(practice[k])
        )
        if clock is not None:
            legal = []
            if clock[w] is not None:
                # Windows only shrink. Preserve enough unused exercises to fill
                # every future static appointment, including tight suffixes.
                end = {
                    k: max(t for t, a, b, _, _ in tasks if k in (a, b))
                    for k in practice
                }
                left = {k: len(practice[k]) - used[k] for k in practice}
                possible = {k for k in end if end[k] >= w and left[k]}
                need = 0
                for j in reversed(range(w + 1, len(clock))):
                    if clock[j] is None:
                        continue
                    need += 1
                    remain = {k for k in end if end[k] >= j}
                    supply = sum(left[k] for k in remain)
                    if supply < need:
                        raise ValueError("Infeasible schedule")
                    if supply == need:
                        possible -= remain
                legal = sorted(possible)
                if not legal:
                    raise ValueError("No legal appointment")
        chosen = max(legal, key=lambda k: values[k]) if legal else None
        moves.append(chosen)
        if chosen is not None:
            k = chosen
            i = practice[k][used[k]]
            if any(b == k for _, a, b, _, _ in active):
                secondary += 1
            # Conditional intervention effect summed across remaining probes.
            for date, a, b, e, _ in active:
                if k in (a, b):
                    gain += effects(e, p[a], p[b])[int(k == b)] * marginal(p[k], trans)
            y = int(tape[k][used[k]] < emission(m, i, p[k]))
            p[k] = update(m, i, p[k], y)
            prior[k] = update(m, i, prior[k])
            used[k] += 1
        for date, a, b, e, _ in active:
            if date == w:
                direct += expected(e, p[a], p[b]) - expected(e, start[a], start[b])
    if clock is not None:
        assert [i is None for i in moves] == [i is None for i in clock]
    return (
        100 * gain / len(tasks),
        100 * direct / len(tasks),
        sum(used.values()),
        secondary,
    ), moves


def study(cache, production, raw, out, reps):
    def load(name):
        return json.loads((production / "art" / f"{name}.json").read_text())

    items, m = load("items"), load("pooled")
    bank = {r["key"] for r in load("T3")}
    index = {q: i for i, (k, q) in enumerate(items["items"])}
    if len(index) != len(items["items"]) or len(m["T"]) != 1:
        raise ValueError("Wrong model")
    with gzip.open(raw) as f:
        tags = annotation(map(json.loads, f))
    pairs = {}
    pools = defaultdict(list)
    for q, i in index.items():
        ks = tags[q]
        assert ks[0] == items["items"][i][0]
        if len(ks) == 2 and len(set(ks)) == 2 and set(ks) <= set(items["kc"]):
            pairs[q] = ks
        if len(ks) == 1:
            pools[ks[0]].append((q, i))
    for v in pools.values():
        v.sort(key=lambda row: (-items["n"][row[1]], row[0]))
    with cache.open("rb") as f:
        db = Plain(f).load()
    folds = defaultdict(list)
    jobs = {}
    for uid, s in db.items():
        key = sha("kt4-student|" + uid)
        fold = int(sha("v2-raw-locked|" + uid)[:16], 16) % 5
        if key in bank:
            assert fold == 4
            jobs[key] = job(s, index, m, items, pairs, pools)
        if fold == 4:
            continue
        rows = list(observations(s, index, m, items, pairs))
        if rows:
            folds[3 if fold == 3 else 0].append(rows)
    assert set(jobs) == bank
    train = np.array([row for records in folds[0] for row in records])
    models = {name: estimate(train, name) for name in ("primary", "additive", "both")}
    checks = validation(folds[3], models, "dev")
    rates = defaultdict(list)
    for q, pair in pairs.items():
        rates[pair].append(items["rate"][index[q]])
    modes = [
        "primary",
        "static",
        "nearest",
        "adaptive",
        "matched_equal",
        "matched_nearest",
        "matched_frozen",
        "matched",
    ]
    if reps < 1:
        raise ValueError("No repetitions")

    def reference(mode):
        return modes.index(
            "matched" if mode.startswith("matched") or mode == "static" else "adaptive"
        )

    outcomes = []
    changes = Counter()
    for key, case in jobs.items():
        if not case:
            continue
        _p, avg, practice, tests = case
        means = {
            (a, b): tuple(
                table(models[model], rates[a, b], avg).mean(axis=0)
                for model in ("both", "primary")
            )
            for _, a, b, r in tests
        }
        rng = np.random.default_rng(int(key[:16], 16))
        samples = []
        for _ in range(reps):
            tape = {k: rng.random(len(pool)) for k, pool in practice.items()}
            paths = []
            for mode in modes:
                clock = paths[1][1] if mode.startswith("matched") else None
                paths.append(run(case, m, models["both"], means, mode, tape, clock))
            samples.append([x for x, path in paths])
            changes.update(
                mode
                for mode, (_, path) in zip(modes, paths, strict=True)
                if path != paths[reference(mode)][1]
            )
        outcomes.append(np.mean(samples, axis=0))
    x = np.asarray(outcomes)
    summary = []
    for j, mode in enumerate(modes):
        summary.append(
            dict(
                policy=mode,
                students=len(x),
                reps=reps,
                gain_pp=x[:, j, 0].mean(),
                direct_pp=x[:, j, 1].mean(),
                practice=x[:, j, 2].mean(),
                secondary_practice=x[:, j, 3].mean(),
                different_trajectories=changes[mode],
                comparator=modes[reference(mode)],
                **paired(x[:, reference(mode), 0], x[:, j, 0]),
            )
        )
    scope = {
        "panel": len(bank),
        "eligible": len(x),
        "all_items": len(index),
        "dual_items": len(pairs),
        "dual_exams": sum(len(r[-1]) for r in jobs.values() if r),
        "train": len(train),
        "real_assessments": sum(
            q in index
            for uid, s in db.items()
            if sha("kt4-student|" + uid) in bank
            for _, q, k, y in s[boundary(s, 150) :]
        ),
        "both_practicable": sum(
            all(r[2][a] and r[2][b] for _, a, b, _ in r[-1]) for r in jobs.values() if r
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    for k, v in [("scope", [scope]), ("validation", checks), ("simulation", summary)]:
        print(k, v, flush=True)
        save(out / f"T3_{k}.csv", v)
    (out / "T3_fit.json").write_text(
        json.dumps({k: v.tolist() for k, v in models.items()}, indent=2) + "\n"
    )

    from .joint_filter import evaluate

    for name in ("additive", "both"):
        evaluate(db, bank, index, m, items, pairs, pools, models[name], out, reps, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", type=int, default=8)
    study(**vars(p.parse_args()))
