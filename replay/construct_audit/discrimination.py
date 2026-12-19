"""Paired resolution of the nine original controller rows on each main experiment."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import combinations
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean

from scipy.stats import t as student_t

from eduplan_v3.engine import C

from .dialogue import save

METHODS = C["controllers"]


def contrast(ids, clusters, a, b):
    delta = [a[i] - b[i] for i in ids]
    avg = fmean(delta)
    residual = defaultdict(list)
    for i, d in zip(ids, delta, strict=True):
        residual[clusters[i]].append(d - avg)
    g = len(residual)
    se = sqrt(g / (g - 1) * fsum(fsum(v) ** 2 for v in residual.values())) / len(ids)
    bound = student_t.ppf(0.975, g - 1) * se
    p = 2 * student_t.sf(abs(avg) / se, g - 1) if se > 0 else float(avg == 0)
    return {
        "difference": avg,
        "low": avg - bound,
        "high": avg + bound,
        "p": p,
        "wins": sum(d > 0 for d in delta),
        "ties": delta.count(0),
        "losses": sum(d < 0 for d in delta),
    }


def holm(rows):
    running = 0.0
    for j, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        running = max(running, min(1, r["p"] * (len(rows) - j)))
        r["p_holm"] = running


def compare(label, rows, metrics, primary, size):
    data = defaultdict(dict)
    clusters = {}
    for r in rows:
        m = r["method"]
        if m not in METHODS:
            continue
        i = r["task"]
        assert i not in data[m] and clusters.setdefault(i, r["student"]) == r["student"]
        data[m][i] = r
    ids = sorted(clusters)
    assert all(set(data[m]) == set(ids) for m in METHODS) and len(ids) == size
    table = []
    for m in METHODS:
        rr = list(data[m].values())
        table.append(
            dict(
                view=label,
                method=m,
                tasks=len(ids),
                students=len(set(clusters.values())),
                **{k: fmean(float(r[k]) for r in rr) for k in metrics},
            )
        )
    out = []
    resolution = []
    for metric in metrics:
        vals = {m: {i: float(data[m][i][metric]) for i in ids} for m in METHODS}
        paired = []
        for a, b in combinations(METHODS, 2):
            paired.append(
                dict(
                    view=label,
                    metric=metric,
                    first=a,
                    second=b,
                    **contrast(ids, clusters, vals[a], vals[b]),
                    same_sequence=sum(
                        data[a][i]["order"] == data[b][i]["order"] for i in ids
                    ),
                )
            )
        holm(paired)
        out.extend(paired)
        values = [{vals[m][i] for m in METHODS} for i in ids]
        resolution.append(
            {
                "view": label,
                "metric": metric,
                "primary": int(metric == primary),
                "tasks": len(ids),
                "students": len(set(clusters.values())),
                "distinct_means_4dp": len({round(r[metric], 4) for r in table}),
                "same_value": sum(len(s) == 1 for s in values),
                "all_zero": sum(s == {0} for s in values),
                "different": sum(len(s) > 1 for s in values),
                "distinct_pairs": sum(r["p_holm"] < 0.05 for r in paired),
                "identical_orders": sum(
                    len({data[m][i]["order"] for m in METHODS}) == 1 for i in ids
                ),
            }
        )
    return table, out, resolution


def build(scope, v3, v4, out):
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(scope, "rt") as f:
        t1 = list(csv.DictReader(f))
    designs = {}
    for v in ("bridge", "narrow", "return"):
        designs[v] = (
            [r for r in t1 if r["view"] == v],
            ("Overall", "GSR", "PR"),
            "GSR",
            425,
        )
    t2 = []
    with gzip.open(v3) as f:
        for l in f:
            r = json.loads(l)
            if r["track"] == 2 and r["h"] == 12:
                t2.append(
                    dict(
                        task=r["id"],
                        student=r["id"],
                        method=r["policy"],
                        order=tuple(x["choice"] for x in r["trace"]),
                        **r["summary"],
                    )
                )
    designs["T2"] = (t2, ("Overall", "GSR", "FirstPass"), "GSR", 300)
    t3 = []
    with gzip.open(v4) as f:
        for l in f:
            r = json.loads(l)
            assert r["world"] == "pooled" and r["h"] == 20
            t3.append(
                {
                    "task": (r["id"], r["rep"]),
                    "student": r["id"],
                    "method": r["policy"],
                    "order": tuple(x[0] for x in r["trace"]),
                    "AreaGain": r["area"],
                    "PostGain": r["gain"],
                    "NetKC": r["net"],
                }
            )
    designs["T3"] = (t3, ("AreaGain", "PostGain", "NetKC"), "PostGain", 600)
    pairs = []
    resolution = []
    for v, args in designs.items():
        table, stats, measures = compare(v, *args)
        save(out / (v + "_nine.csv"), table)
        pairs.extend(stats)
        resolution.extend(measures)
    save(out / "pairs.csv", pairs)
    save(out / "resolution.csv", resolution)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("scope", "v3", "v4", "out"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
