"""Student-disjoint, prefix-only XES task builder. Correctness is evaluator-only."""

from __future__ import annotations
import json, gzip
from collections import defaultdict, Counter
from statistics import fmean
from .build import src, save, C, rng, digest


def partition(uid, salt):
    return int(digest(f"{salt}|{uid}")[:16], 16) % 5


def prepare(source):
    earliest = defaultdict(dict)
    # Join segments per learner and keep the earliest exposure to each question.
    with gzip.open(source, "rt", encoding="utf8") as file:
        for line in file:
            v = json.loads(line)
            u = v["student_id"]
            if not u:
                continue
            rows = [
                (int(ts), i, int(q), int(k), int(y))
                for i, (ts, q, k, y, repeat) in enumerate(
                    zip(
                        v["timestamps"],
                        v["questions"],
                        v["concepts"],
                        v["responses"],
                        v["is_repeat"],
                    )
                )
                if y in ("0", "1")
                and q.isdigit()
                and k.isdigit()
                and ts.isdigit()
                and repeat == "0"
                and int(ts) > 0
            ]
            if not rows:
                continue
            rows.sort()
            for ts, i, q, k, y in rows:
                old = earliest[u].get(q)
                if old is None or ts < old[0]:
                    earliest[u][q] = (ts, q, k, y)
    return {u: sorted(v.values()) for u, v in earliest.items()}


def rates(people, alpha=None):
    fit = defaultdict(Counter)
    for uid, seq in people.items():
        fold = partition(uid, "v2-raw-locked")
        if fold >= 3 and (alpha is None or fold == 4):
            continue
        for ts, q, k, y in seq:
            fit[q][1 - y] += 1
    mean = sum(z[1] for z in fit.values()) / sum(z[1] + z[0] for z in fit.values())

    def pred(q, a):
        z = fit.get(q, {0: 0, 1: 0})
        return (z[1] + a * mean) / (z[0] + z[1] + a)

    if alpha is not None:
        return mean, {q: pred(q, alpha) for q in fit}
    grid = [0.5, 1, 2, 5, 10, 20, 50, 100, 500]
    err = {a: 0.0 for a in grid}
    n = 0
    null = 0
    for uid, seq in people.items():
        if partition(uid, "v2-raw-locked") != 3:
            continue
        for ts, q, k, y in seq:
            n += 1
            null += (mean - (1 - y)) ** 2
            for a in grid:
                err[a] += (pred(q, a) - (1 - y)) ** 2
    best = min(grid, key=err.get)
    return best, dict(
        validation_mse=err[best] / n, global_mse=null / n, validation_items=n
    )


def make(people):
    alpha, meta = rates(people)
    mean, fit = rates(people, alpha)
    gen = rng(3)
    pool = []
    m = C["history_length"]
    quota = C["probe_count"]
    folds = Counter()
    for uid, seq in sorted(people.items()):
        fold = partition(uid, "v2-raw-locked")
        folds[fold] += 1
        if fold != 4 or len(seq) <= m:
            continue
        prefix = defaultdict(list)
        future = defaultdict(list)
        # Stop at the first eligible timestamp after a minimum of m observations.
        # Look ahead ONLY at the availability of question IDs for each KC.
        remaining = Counter(k for ts, q, k, y in seq)
        viable = set()
        for j, (ts, q, k, y) in enumerate(seq, 1):
            remaining[k] -= 1
            prefix[k].append(y)
            if remaining[k] >= max(4, quota) and min(prefix[k]) == 0:
                viable.add(k)
            else:
                viable.discard(k)
            if j >= m and len(viable) >= 2 and j < len(seq) and seq[j][0] > ts:
                break
        else:
            continue
        for ts, q, k, y in seq[j:]:
            if k in prefix:
                future[k].append((q, y))
        # Choose the two weakest eligible KCs by prefix only. Never filter on future outcomes.
        eligible = [
            k for k in prefix if min(prefix[k]) == 0 and len(future[k]) >= max(4, quota)
        ]
        if len(eligible) < 2:
            continue
        targets = sorted(
            eligible, key=lambda k: (fmean(prefix[k]), -len(prefix[k]), k)
        )[:2]
        labels = {k: "KC" + str(j + 1) for j, k in enumerate(targets)}
        cards = []
        for k in targets:
            for q, y in future[k][:10]:
                cards.append(
                    (dict(kc=labels[k], difficulty=round(fit.get(q, mean), 4)), y)
                )
        gen.shuffle(cards)
        record = {
            "prefix": {labels[k]: [sum(prefix[k]), len(prefix[k])] for k in targets},
            "quota": quota,
        }
        task = dict(
            unit=digest("raw-XES-split|" + uid),
            goal=list(labels.values()),
            public=record,
            catalog=[r for r, y in cards],
            private=dict(correct=[y for r, y in cards], prefix_n=j),
        )
        pool.append((fmean(r["difficulty"] for r, y in cards), task))
    groups = defaultdict(list)
    pool.sort(key=lambda x: x[0])
    for j, (level, t) in enumerate(pool):
        groups[("Low", "Medium", "High")[min(2, 3 * j // len(pool))]].append(t)
    print("counts", folds, len(pool), flush=True)
    save(
        3,
        groups,
        dict(
            meta,
            source="XES3G5M chronological joined segments",
            global_prior=mean,
            fit_students=sum(folds[i] for i in range(4)),
            held_out_students=folds[4],
            eligible_students=len(pool),
            smoothing=alpha,
        ),
    )


if __name__ == "__main__":
    source = src / "xes_sequences.jsonl.gz"
    make(prepare(source))
