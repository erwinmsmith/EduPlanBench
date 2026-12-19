"""Use the private V4 production release. No model credentials or online requests."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .simulator import Simulation


def regroup(order):
    """Preserve every empty practice slot at its original timestamp."""
    valid = iter(sorted(i for i in order if i >= 0))
    return [next(valid) if i >= 0 else -1 for i in order]


class Replay:
    def __init__(self, sequence):
        self.it = iter(sequence)

    def __call__(self, view, width):
        return [next(self.it)], {}


class Display:
    def __init__(self, mode):
        self.mode = mode
        self.cursor = 0

    def __call__(self, view, width):
        table = view["table"]
        if self.mode == "visible_min":
            # Exactly the rounded field seen by the agent. No event history or action model.
            return [min(table, key=lambda row: (row[1], row[0]))[0]], {}
        seen = view["recent"]
        valid = {r[0] for r in table}
        if seen and seen[-1][1] == 0 and seen[-1][0] in valid:
            return [seen[-1][0]], {}
        while self.cursor % 12 not in valid:
            self.cursor += 1
        i = self.cursor % 12
        self.cursor += 1
        return [i], {}


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def audit(kt, root, out):
    data = {t["id"]: t for t in kt.D}
    results = defaultdict(dict)
    check = defaultdict(Counter)
    with gzip.open(root / "main/episodes.jsonl.gz") as f:
        for line in f:
            r = json.loads(line)
            tid = r["id"]
            k = r["policy"]
            rep = r["rep"]
            assert r["h"] == 20 and r["world"] == "pooled" and not r["freeze"]
            assert (tid, rep) not in results[k]
            results[k][tid, rep] = r["gain"]
            # Offline paired intervention only. The histogram of the completed
            # trace is private and cannot serve as a deployable baseline.
            order = [a[0] if a[1] != "invalid" else -1 for a in r["trace"]]
            grouped = regroup(order)
            assert len(order) == 20
            s = kt.run3(data[tid], rep, "pooled", k, 20, Replay(grouped), keep=True)
            same = all(
                s[j] == r[j]
                for j in [
                    "pre",
                    "post",
                    "gain",
                    "net",
                    "correct",
                    "learned",
                    "lost",
                    "nvalid",
                ]
            )
            assert same, [
                (key, s[key], r[key])
                for key in ("post", "gain", "pre", "net", "nvalid")
            ]
            observed = [v for v in r["trace"] if v[1] != "invalid"]
            assert sorted(observed, key=lambda a: a[0]) == [
                v for v in s["trace"] if v[1] != "invalid"
            ]
            check[k].update(
                episodes=1,
                changed=int(
                    [i for i in order if i >= 0] != [i for i in grouped if i >= 0]
                ),
                same_terminal=int(same),
                area_changed=int(abs(s["area"] - r["area"]) > 1e-10),
            )
    assert len(results) == 15 and all(len(v) == 2 * len(data) for v in results.values())
    write(
        out / "T3_reorder.csv", [dict(method=k, **v) for k, v in sorted(check.items())]
    )
    for t in data.values():
        for rep in (0, 1):
            key = t["id"], rep
            for mode in ("visible_min", "repeat_error_else_cycle"):
                q = kt.run3(t, rep, "pooled", mode, 20, Display(mode))
                results[mode][key] = q["gain"]
            for m in ("KT", "KTblind"):
                assert results[m][key] == kt.run3(t, rep, "pooled", m, 20)["gain"]
            for mode in ("KT", "KTblind", "visible_min"):
                q = kt.run3(
                    t,
                    rep,
                    "action",
                    mode,
                    20,
                    Display(mode) if mode == "visible_min" else None,
                )
                results["action_" + mode][key] = q["gain"]
    rows = []
    for k in sorted(results):
        reference = "action_KT" if k.startswith("action_") else "KT"
        means = {tid: fmean(results[k][tid, j] for j in (0, 1)) for tid in data}
        diff = [
            means[tid] - fmean(results[reference][tid, j] for j in (0, 1))
            for tid in data
        ]
        rows.append(
            {
                "policy": k,
                "students": len(data),
                "mean_gain_pp": fmean(means.values()),
                "reference": reference,
                "mean_difference_pp": fmean(diff),
                "wins": sum(d > 0 for d in diff),
                "ties": diff.count(0),
                "losses": sum(d < 0 for d in diff),
            }
        )
    write(out / "T3_policies.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("production", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.production.resolve()
    target = args.out.resolve()
    target.mkdir(exist_ok=True, parents=True)
    audit(Simulation(root / "art"), root, target)
