import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from contrast import constraints, order_mask, positions, sat, select
from core import dump, group, jlog, save
from ranks import reverse_filter, run

data = json.loads(Path("paired_records.json").read_text())
exercises = json.loads(Path("paired_items.json").read_text())


def all_constraints(hist):
    return tuple(
        sorted(
            set(
                w
                for k in {r["task"] for r in hist}
                for w in constraints([r["behavior"] for r in hist if r["task"] == k])
            )
        )
    )


def series(A):
    X = []
    B = A + 1
    for (u,), s in group([r for r in data if r["task"] in [A, B]], ("id",)).items():
        h = []
        last = {}
        for r in sorted(s, key=lambda a: a["seq"]):
            k = r["task"]
            h.append(r)
            if k in last and r["raw"] == last[k]["raw"]:
                last[k] = r
                continue
            last[k] = r
            if len(last) < 2:
                continue
            C = all_constraints(h)
            cur = all_constraints([r])
            unit = all_constraints([x for x in h if x["task"] == k])
            latest = all_constraints(list(last.values()))
            rank = select(C)
            X.append(
                dict(
                    id=u,
                    task=k,
                    i=r["i"],
                    cohort=r["cohort"],
                    C=C,
                    cur=cur,
                    unit=unit,
                    latest=latest,
                    minimal=rank,
                    hist=list(h),
                )
            )
    return X


def collision(X, mode):
    d = defaultdict(list)
    for r in X:
        H = r["hist"]
        fn = r["task"]
        if mode == "current":
            h = H[-1:]
        if mode == "unit":
            h = [x for x in H if x["task"] == fn]
        if mode == "latest":
            h = sorted({x["task"]: x for x in H}.values(), key=lambda r: r["task"])
        if mode == "two":
            h = H[-2:]
        d[r["cohort"], tuple((x["task"], x["raw"], x["correct"]) for x in h)].append(r)
    w = []
    pairs = 0
    for y in d.values():
        for a, b in combinations(y, 2):
            if a["id"] == b["id"]:
                continue
            pairs += 1
            common = select(tuple(sorted(set(a["C"] + b["C"]))))
            if common.bit_count() > min(
                a["minimal"].bit_count(), b["minimal"].bit_count()
            ):
                w.append(
                    [
                        a["task"],
                        a["cohort"],
                        a["id"],
                        a["i"],
                        b["id"],
                        b["i"],
                        a["minimal"].bit_count(),
                        b["minimal"].bit_count(),
                        common.bit_count(),
                    ]
                )
    return dict(mode=mode, pairs=pairs, conflicts=len(w), witnesses=w)


def main():
    metrics = []
    extra = []
    certs = {}
    for k in (3, 5):
        T = series(k)
        N = len(exercises[str(k)]["rows"])
        order = list(range(N - 1, -1, -1))
        print(k, "n", len(T), "columns", N, flush=True)
        for c in (216, 326, 0):
            X = [r for r in T if c == 0 or r["cohort"] == c]
            tr = []
            Counter()
            for r in X:
                C = r["C"]
                z = r["minimal"]
                seq = r["hist"]
                q = seq[-1]
                row = dict(
                    pair=k,
                    cohort=r["cohort"],
                    id=r["id"],
                    task=r["task"],
                    i=r["i"],
                    seq=q["seq"],
                    length=len(seq),
                    gap=q["seq"] - max(a["seq"] for a in seq if a["task"] != r["task"]),
                    opt=z.bit_count(),
                    cards=[N - j for j in positions(z)],
                )
                for label in ["cur", "unit", "latest"]:
                    sel = select(r[label])
                    row[label + "_valid"] = int(sat(C, sel))
                    row[label + "_impossible"] = int(sel.bit_count() < z.bit_count())
                for label, m in [
                    ("forward", order_mask(C, order)),
                    ("prune", order_mask(C, order, True)),
                    ("reverse", reverse_filter(C, order)),
                ]:
                    assert sat(C, m)
                    row[label] = m.bit_count()
                tr.append(row)
            summary = dict(
                cohort=c,
                pair=k,
                people=len({r["id"] for r in X}),
                revisions=len(X),
                **{
                    i: sum(r[i] for r in tr)
                    for i in [
                        "opt",
                        "forward",
                        "prune",
                        "reverse",
                        "cur_valid",
                        "unit_valid",
                        "latest_valid",
                        "cur_impossible",
                        "unit_impossible",
                        "latest_impossible",
                    ]
                },
            )
            print(summary, flush=True)
            metrics.append(summary)
            if c == 0:
                jlog("pair%d" % k, tr)
                for mode in ("current", "unit", "latest", "two"):
                    r = collision(X, mode)
                    extra.append(dict(r, pair=k))
                    print(mode, r["pairs"], r["conflicts"], flush=True)
                certs[k] = run(X, N)
    save("paired_summary", metrics)
    dump("paired_collisions", extra)
    dump("paired_cert", certs)


if __name__ == "__main__":
    main()
