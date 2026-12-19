"""Recheck matched resolution on every available T2 and T3 budget."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from .dialogue import save
from .discrimination import METHODS, compare


def study(v3, v4, out):
    groups = defaultdict(list)
    with gzip.open(v3) as f:
        for r in map(json.loads, f):
            if r["track"] == 2 and r["policy"] in METHODS:
                groups["T2", r["h"]].append(
                    dict(
                        task=r["id"],
                        student=r["id"],
                        method=r["policy"],
                        order=tuple(x["choice"] for x in r["trace"]),
                        **r["summary"],
                    )
                )
    with gzip.open(v4) as f:
        for r in map(json.loads, f):
            assert r["world"] == "pooled" and not r["freeze"]
            if r["policy"] in METHODS:
                groups["T3", r["h"]].append(
                    {
                        "task": (r["id"], r["rep"]),
                        "student": r["id"],
                        "method": r["policy"],
                        "order": tuple(x[0] for x in r["trace"]),
                        "PostGain": r["gain"],
                        "AreaGain": r["area"],
                        "NetKC": r["net"],
                    }
                )
    assert set(groups) == {
        (v, h) for v, main in [("T2", 12), ("T3", 20)] for h in (10, main, 30, 50, 100)
    }
    tables, pairs, stats = [], [], []
    cohorts = {}
    for (v, h), rows in sorted(groups.items()):
        roster = {r["student"] for r in rows}
        assert len(roster) == 300 and cohorts.setdefault(v, roster) == roster
        metrics = (
            ("Overall", "GSR", "FirstPass", "MisAcc", "RemMatch")
            if v == "T2"
            else ("AreaGain", "PostGain", "NetKC")
        )
        t, p, s = compare(
            v, rows, metrics, metrics[1], 600 if (v, h) == ("T3", 20) else 300
        )
        tables.extend(dict(h=h, **r) for r in t)
        pairs.extend(dict(h=h, **r) for r in p)
        stats.extend(dict(h=h, **r) for r in s)
    out.mkdir(exist_ok=True, parents=True)
    for v in ("T2", "T3"):
        save(out / (v + "_horizons.csv"), [r for r in tables if r["view"] == v])
    save(out / "horizon_pairs.csv", pairs)
    save(out / "horizon_resolution.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("v3", "v4", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
