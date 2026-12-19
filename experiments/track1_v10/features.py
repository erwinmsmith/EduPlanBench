"""Chronological context, a disjoint item prior and unpenalized calibration."""

import csv
import json
import math
import sys
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

Event = namedtuple("Event", "t test mode item reply correct arm install")


def section(q):
    return ".".join(q.split(".")[:2])


def read(name):
    data = defaultdict(list)
    with open(name + ".csv", newline="") as src:
        for u, a, i, test, l, q, r, t, y in csv.reader(src):
            data[u].append(
                Event(
                    int(t),
                    sys.intern(test),
                    int(l),
                    sys.intern(q),
                    sys.intern(r),
                    int(y),
                    sys.intern(a),
                    int(i),
                )
            )
    for arr in data.values():
        arr.sort(key=lambda x: x.t)
    return data


def batches(arr):
    by = defaultdict(list)
    for r in arr:
        by[r.test].append(r)
    return sorted(by.values(), key=lambda v: (v[0].t, v[-1].t, v[0].test))


def split_prior(train):
    counts = defaultdict(Counter)
    for u, v in train.items():
        if int(u, 16) % 2:
            continue
        for x in v:
            if x.mode == 0:
                counts[x.item][x.correct] += 1
    total = sum(map(lambda c: c[1], counts.values())) / sum(
        sum(c.values()) for c in counts.values()
    )
    return {
        "overall": total,
        "items": {q: c[1] / sum(c.values()) for q, c in counts.items()},
    }


def ratio(d, k):
    yes, n = d[k]
    return [yes / n if n else 0, int(n > 0)]


def add(d, k, y):
    d[k][0] += y
    d[k][1] += 1


def features(arr, prior, make):
    complete = sorted(batches(arr), key=lambda v: v[-1].t)
    b = 0
    recent = {}
    past = defaultdict(list)
    rolling = defaultdict(lambda: [0, 0])
    limited = defaultdict(lambda: [0, 0])
    latest = defaultdict(lambda: [0, 0])
    previous = []
    for v in batches(arr):
        t = v[0].t
        while b < len(complete) and complete[b][-1].t < t:
            z = complete[b]
            b += 1
            # End-time ties are merged into a single most recent block.
            if not previous or z[-1].t != previous[-1].t:
                previous = []
                limited.clear()
                recent.clear()
            previous.extend(z)
            for r in z:
                recent[r.item] = r
                for k in ("all", section(r.item)):
                    add(limited, k, r.correct)
                past[r.item].append(r)
                for k in ("all", section(r.item)):
                    add(rolling, k, r.correct)
            # A latest-result cache is computed from the last observation per item.
        if any(x.mode != 0 for x in v):
            continue
        latest.clear()
        for q, h in past.items():
            last = max(h, key=lambda r: r.t)
            for k in ("all", section(q)):
                add(latest, k, last.correct)
        for event in v:
            q = event.item
            sec = section(q)
            h = sorted(past.get(q, ()), key=lambda r: r.t)
            assert all(r.t < t and r.test != event.test for r in h)

            def previous_item(last):
                if last is None:
                    return [0, 0, 0, 0]
                return [1, last.correct, last.mode, math.log1p(t - last.t)]

            # The target answer, response time and learner ID are never features.
            a = [1, prior["items"].get(q, prior["overall"])]
            prev = (
                previous_item(recent.get(q))
                + ratio(limited, "all")
                + ratio(limited, sec)
            )
            cache = (
                previous_item(h[-1] if h else None)
                + ratio(latest, "all")
                + ratio(latest, sec)
            )
            good = sum(r.correct for r in h)
            bag = (
                [math.log1p(good), math.log1p(len(h) - good)]
                + ratio(rolling, "all")
                + ratio(rolling, sec)
            )
            hist = []
            for status in (0, 1):
                last = next((x for x in reversed(h) if x.correct == status), None)
                hist.extend(
                    [int(last is not None), math.log1p(t - last.t) if last else 0]
                )
            hist.extend(
                [
                    sum(a.correct != b.correct for a, b in zip(h, h[1:])),
                    len({x.reply for x in h if not x.correct}),
                ]
            )
            make(event, t, a + prev + cache + bag + hist, h)


VIEWS = {
    "item": 2,
    "previous_set": 10,
    "last_per_item": 18,
    "counts": 24,
    "history": 30,
}


def fit(X, y):
    mu = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1
    mu[0] = 0
    X = (X - mu) / scale

    def f(w):
        z = np.einsum("ij,j->i", X, w)
        return (np.logaddexp(0, z) - y * z).mean(), np.einsum(
            "ij,i->j", X, expit(z) - y
        ) / len(y)

    v = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    assert np.isfinite(v.x).all() and np.isfinite(v.fun)
    if not v.success:
        raise ValueError(v.message)
    return dict(mu=mu.tolist(), scale=scale.tolist(), w=v.x.tolist())


def training():
    train = read("train")
    print("train learners", len(train), flush=True)
    prior = split_prior(train)
    X = []
    Y = []

    def save(x, t, values, h):
        X.append(values)
        Y.append(x.correct)

    for u, arr in train.items():
        if int(u, 16) % 2:
            features(arr, prior, save)
    Z = np.asarray(X, dtype=float)
    X.clear()
    assert Z.shape[1] == VIEWS["history"]
    print("calibration", Z.shape, flush=True)
    models = {k: fit(Z[:, :d], np.asarray(Y, dtype=float)) for k, d in VIEWS.items()}
    Path("fitted.json").write_text(json.dumps(dict(prior=prior, models=models)))
    print("done")


if __name__ == "__main__":
    training()
