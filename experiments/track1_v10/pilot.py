"""Strictly forward replay, with no agent access to the unopened mark."""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from features import VIEWS, features, read, section
from planner import adaptive, execute, fixed
from scipy.special import expit
from scipy.stats import binomtest


def save(name, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def predict(models, x):
    out = {}
    for k, d in VIEWS.items():
        m = models[k]
        s = math.fsum((x[i] - m["mu"][i]) * m["w"][i] / m["scale"][i] for i in range(d))
        assert math.isfinite(s)
        out[k] = float(expit(s))
    return out


def report(name, rows, cols):
    totals = []
    pairs = [("history_dyn", k) for k in cols if k != "history_dyn"]
    for mode, keep in [
        ("all", rows),
        ("week", [r for r in rows if r["span"] >= 7 * 86400]),
        ("new_only", [r for r in rows if not r["seen"]]),
    ]:
        if not keep:
            continue
        for a, b in pairs:
            by = defaultdict(int)
            for r in keep:
                by[r["user"]] += r[b] - r[a]
            w = sum(t > 0 for t in by.values())
            l = sum(t < 0 for t in by.values())
            totals.append(
                dict(
                    scope=mode,
                    policy=b,
                    users=len(by),
                    blocks=len(keep),
                    items=sum(t["n"] for t in keep),
                    checks=sum(t[b] for t in keep),
                    target=sum(t[a] for t in keep),
                    saving=sum(by.values()),
                    learner_wins=w,
                    learner_ties=len(by) - w - l,
                    learner_losses=l,
                    sign_test=binomtest(w, w + l).pvalue if w + l else 1,
                )
            )
    save(name + "_comparisons", totals)
    print(
        name,
        "all checks",
        [(x["policy"], x["checks"]) for x in totals if x["scope"] == "all"],
        flush=True,
    )


def pilot(name):
    fit = json.loads(Path("fitted.json").read_text())
    data = read(name)
    rows = []
    people = []
    steps = []
    for u, arr in data.items():
        panels = defaultdict(list)
        arm = arr[0].arm

        def add(x, t, f, h):
            pred = predict(fit["models"], f)
            panels[x.test, section(x.item)].append((x, pred, t, h))

        features(arr, fit["prior"], add)
        people.append(
            dict(
                user=u,
                arm=arm,
                switched=int(len({x.arm for x in arr}) > 1),
                sets=len(set(x.test for x in arr if x.mode == 0)),
                study=sum(x.mode for x in arr),
                answers=sum(x.mode == 0 for x in arr),
                correct=sum(x.correct for x in arr if x.mode == 0),
                duration=arr[-1].t - arr[0].t,
            )
        )
        for (test, sec), samples in panels.items():
            original = [v[0].item for v in samples]
            # Use a deterministic item catalogue order. The mark and the position
            # within the target session are never used for ranking.
            samples.sort(key=lambda v: v[0].item)
            y = tuple(v[0].correct for v in samples)
            n = len(y)
            t = samples[0][2]
            orig = sorted(range(n), key=lambda j: samples[j][0].t)
            chronological, route = execute(y, (orig, orig))
            info = dict(
                user=u,
                session=test,
                section=sec,
                n=n,
                route=route,
                span=t - arr[0].t,
                seen=sum(bool(v[3]) for v in samples),
                week_repeated=sum(
                    bool(v[3]) and t - v[3][0].t >= 7 * 86400 for v in samples
                ),
                distinct_items=len(set(original)),
            )
            costs = {"logged": len(chronological), "open_report": len(set(y))}
            plans = {}
            for k in VIEWS:
                p = [v[1][k] for v in samples]
                assert all(0 <= x <= 1 for x in p)
                base, fc = fixed(p)
                adapt, ac = adaptive(p)
                assert ac <= fc + 1e-10
                dyn, label = execute(y, adapt)
                static, other = execute(y, (base, base))
                assert route == label == other
                costs[k + "_fixed"] = len(static)
                costs[k + "_dyn"] = len(dyn)
                if k == "history":
                    plans = dict(
                        prior=p,
                        adaptive=adapt,
                        fixed=base,
                        dpath=dyn,
                        fpath=static,
                        estimated_adaptive=ac,
                        estimated_fixed=fc,
                    )
            rows.append(dict(**info, **costs))
            steps.append(
                dict(
                    **info,
                    **plans,
                    items=[x[0].item for x in samples],
                    replies=[v[0].reply for v in samples],
                    marks=y,
                )
            )
    save(name + "_people", people)
    save(name + "_blocks", rows)
    with gzip.open(name + "_decisions.jsonl.gz", "wt") as f:
        for item in steps:
            f.write(json.dumps(item, separators=(",", ":")) + "\n")
    report(name, rows, costs)
    print(
        "users",
        len(data),
        "sets",
        sum(x["sets"] for x in people),
        len(rows),
        Counter(x["route"] for x in rows),
    )


if __name__ == "__main__":
    for name in ("feb", "mar"):
        pilot(name)
