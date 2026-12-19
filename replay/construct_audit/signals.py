"""Exploratory tests of which extra observed signals forecast real held-out events."""

import argparse
import gzip
import json
import pickle
from collections import defaultdict
from hashlib import sha256
from itertools import groupby
from math import log1p
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .dialogue import exchanges, native_case, save


def compare(group, score, baseline):
    unique, index = np.unique(group, return_inverse=True)
    diffs = score - baseline
    weights = np.bincount(index)
    sums = np.bincount(index, weights=diffs)
    means = sums / weights
    rng = np.random.default_rng(42)
    boot = np.concatenate(
        [
            np.mean(rng.choice(means, size=(100, len(unique))), axis=1)
            for _ in range(100)
        ]
    )
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "groups": len(unique),
        "events": len(score),
        "loss": np.mean(score),
        "macro_loss": np.mean(np.bincount(index, weights=score) / weights),
        "paired_delta": means.mean(),
        "low": lo,
        "high": hi,
    }


def dialogue(args):
    reserved = {json.loads(l)["unit"] for l in args.bank.read_text().splitlines()}
    train = []
    test = []
    with gzip.open(args.mathdial) as f:
        for line in f:
            raw = native_case(json.loads(line))
            if not raw:
                continue
            key, context, ref = raw
            seq = list(exchanges(ref["dialogue"]))
            for j, (tag, text, reply) in enumerate(seq[:-1]):
                y = seq[j + 1][0]
                if y == "unknown" or tag == "unknown":
                    continue
                row = (
                    key,
                    context["student_work"],
                    j,
                    tag,
                    y,
                    context["question"],
                    " ".join(a for _, a, _ in seq[: j + 1]),
                    reply,
                    " ".join(s for _, _, s in seq[:j]),
                )
                (test if key in reserved else train).append(row)
    rows = train + test
    labels = np.array([r[4] for r in rows])
    n = len(train)
    assert not {r[0] for r in train}.intersection(r[0] for r in test)
    strata = defaultdict(list)
    for i, r in enumerate(test):
        strata[r[:4]].append(i)
    shifted = np.arange(len(test))
    for ix in strata.values():
        shifted[ix] = np.roll(ix, 1)
    matched = np.flatnonzero(shifted != np.arange(len(test)))

    def text(j):
        v = TfidfVectorizer()
        v.fit([r[j] for r in train])
        return v.transform([r[j] for r in rows])

    forms = [{"step": str(r[2]), "act": r[3]} for r in rows]
    meta = DictVectorizer().fit(forms[:n]).transform(forms)
    x = hstack([meta, text(1), text(5), text(6)], format="csr")
    reply = text(7)
    history = text(8)
    yy = labels[n:]
    groups = np.array([r[0] for r in test])
    results = []
    for label, features in [
        ("teacher", x),
        ("latest", hstack([x, reply], format="csr")),
        ("full", hstack([x, reply, history], format="csr")),
    ]:
        model = LogisticRegression(max_iter=1000).fit(features[:n], labels[:n])
        if label == "teacher":
            rowids = np.arange(len(yy))
            colids = np.searchsorted(model.classes_, yy)
        pred = model.predict_proba(features[n:])
        loss = -np.log(pred[rowids, colids])
        if label == "teacher":
            baseline = loss
        accurate = model.classes_[pred.argmax(axis=1)] == yy
        results.append(
            dict(
                model=label,
                subset="all",
                fit_events=n,
                accuracy=accurate.mean(),
                **compare(groups, loss, baseline),
            )
        )
        if label == "latest":
            z = hstack([x[n:], reply[n:][shifted]], format="csr")
            swap = model.predict_proba(z)
            alt = -np.log(swap[rowids, colids])
            for name, s, p in [("swapped", alt, swap), ("linked", loss, pred)]:
                results.append(
                    dict(
                        model=name,
                        subset="multiple",
                        fit_events=n,
                        accuracy=(model.classes_[p.argmax(axis=1)] == yy)[
                            matched
                        ].mean(),
                        **compare(groups[matched], s[matched], alt[matched]),
                    )
                )
    save(args.out / "T2_signal.csv", results)


class Plain(pickle.Unpickler):
    def find_class(self, *a):
        raise ValueError("Expected built-ins only")


def sha(s):
    return sha256(s.encode()).hexdigest()


def boundary(seq, n):
    n = min(n, len(seq))
    while n < len(seq) and seq[n][0] == seq[n - 1][0]:
        n += 1
    return n


def knowledge(args):
    def load(file):
        return json.loads((args.production / "art" / file).read_text())

    m = load("pooled.json")
    items = load("items.json")
    idx = {tuple(pair): i for i, pair in enumerate(items["items"])}
    roster = {t["key"]: t for t in load("T3.json")}
    with args.cache.open("rb") as f:
        db = Plain(f).load()
    train = []
    test = []
    encountered = set()
    for uid, seq in db.items():
        fold = int(sha("v2-raw-locked|" + uid)[:16], 16) % 5
        key = sha("kt4-student|" + uid)
        if fold != 3 and key not in roster:
            continue
        start = boundary(seq, 40)
        cut = boundary(seq, 150)
        if start >= cut:
            continue
        avg = sum(r[3] for r in seq[:start]) / start
        group = sum(avg > b for b in items["strata"])
        pool = {k for _, q, k, _ in seq[start:cut] if (k, q) in idx}
        if key in roster:
            encountered.add(key)
            assert fold == 4 and group == roster[key]["group"]
            pool = {kc["k"] for kc in roster[key]["kcs"]}
        p = {k: m["pi"][group] for k in pool}
        total = 0
        last = {}
        # Freeze all features before processing any outcomes at the same timestamp.
        pos = start
        for time, entries in groupby(seq[start:], key=lambda r: r[0]):
            chunk = list(entries)
            for _, q, k, y in chunk:
                if k not in pool or (k, q) not in idx or pos < cut:
                    continue
                i = idx[k, q]
                a, b = m["E"][i]
                pred = a * (1 - p[k]) + b * p[k]
                old_t, old_pos, old_correct = last[k]
                gap = pos - old_pos
                row = (
                    key,
                    y,
                    items["rate"][i],
                    pred,
                    p[k],
                    avg,
                    log1p(time - old_t),
                    log1p(gap),
                    (total - old_correct) / gap if gap else 0,
                    int(gap > 0),
                )
                (test if key in roster else train).append(row)
            for _, q, k, y in chunk:
                if k not in pool or (k, q) not in idx:
                    continue
                i = idx[k, q]
                a, b = m["E"][i]
                if not y:
                    a, b = 1 - a, 1 - b
                posterior = p[k] * b / (p[k] * b + (1 - p[k]) * a)
                low, high = m["T"][m["B"][i]]
                p[k] = low * (1 - posterior) + high * posterior
            pos += len(chunk)
            total += sum(r[3] for r in chunk)
            for _, q, k, y in chunk:
                if k in pool:
                    last[k] = time, pos, total
    assert encountered == set(roster)
    arr = np.array([r[1:] for r in train + test])
    groups = np.array([r[0] for r in test])
    n = len(train)
    y = arr[n:, 0]
    results = []
    for tag, cols in [("independent", 5), ("spacing", 7), ("intervening_feedback", 9)]:
        x = arr[:, 1:cols]
        scaled = csr_matrix(StandardScaler().fit(x[:n]).transform(x))
        model = LogisticRegression(max_iter=1000).fit(scaled[:n], arr[:n, 0])
        pred = model.predict_proba(scaled[n:])[:, 1]
        loss = (pred - y) ** 2
        if tag == "independent":
            baseline = loss
        results.append(dict(model=tag, fit_events=n, **compare(groups, loss, baseline)))
    save(args.out / "T3_signal.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("bank", "mathdial", "cache", "production", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    dialogue(args)
    knowledge(args)
