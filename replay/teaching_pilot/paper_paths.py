"""Decompose full-budget paired changes using recorded actions, deliveries and marks."""

import argparse
from itertools import combinations
from pathlib import Path

from .paper_run import CONTROLLERS, RULES
from .paper_tables import N, load, save


def outcomes(track, r):
    if track == 1:
        return {
            a["error"]
            for s in r["log"]
            for a in s["actions"]
            if a["stage"] == "transfer" and a["mark"]
        }
    return {p["pupil"] for p in r["packets"]}


def compare(a, b):
    return [
        len(a | b),
        len(a & b),
        len(a - b),
        len(b - a),
        int(len(a) > len(b)),
        int(len(a) < len(b)),
        int(len(a) == len(b)),
    ]


def compare_course(r, s):
    a = outcomes(1, r)
    b = outcomes(1, s)
    return [*compare(a, b), int(bool(a)), int(bool(b))]


def compare_room(r, s):
    a = outcomes(2, r)
    b = outcomes(2, s)

    def changes(row):
        removed = {p for step in row["log"] for p in step["withdrawn"]}
        return [
            len(removed),
            len(removed & outcomes(2, row)),
            sum(score["mixed"] and score["multistage"] for score in row["scores"]),
        ]

    return [*compare(a, b), *changes(r), *changes(s)]


def compare_term(r, s):
    if r["tape"] != s["tape"]:
        raise ValueError("Tape mismatch")
    diffs = [x["item"] != y["item"] for x, y in zip(r["log"], s["log"], strict=True)]
    return [
        int(bool(diffs)),
        int(any(diffs)),
        len(diffs),
        sum(diffs),
        int(sum(diffs) > 1),
    ]


def build(main, rules, out, *, controllers=CONTROLLERS):
    out.mkdir(exist_ok=True, parents=True)
    cols = ["Union", "Shared", "Only A", "Only B", "More A", "More B", "Tie"]
    for t in N:
        groups = {
            1: [*cols, "Reached A", "Reached B"],
            2: [
                *cols,
                "Withdrawn A",
                "Restored A",
                "Mixed across periods A",
                "Withdrawn B",
                "Restored B",
                "Mixed across periods B",
            ],
            3: [
                "Active streams",
                "Changed streams",
                "Days",
                "Changed days",
                "Multiple differences",
            ],
        }
        fn = {1: compare_course, 2: compare_room, 3: compare_term}[t]
        rows = {}
        for d, e in zip(
            load(main, 4, t, controllers, N[t]),
            load(rules, 4, t, RULES[t], N[t]),
            strict=True,
        ):
            for tape in [0, 1] if t == 3 else [None]:
                runs = [r for r in d["runs"] + e["runs"] if r.get("tape") == tape]
                for a, b in combinations(runs, 2):
                    pair = (a["mode"], b["mode"])
                    v = rows.setdefault(pair, [0] * len(groups[t]))
                    rows[pair] = [x + y for x, y in zip(v, fn(a, b), strict=True)]
        save(
            out,
            f"paths_T{t}",
            ["A", "B", *groups[t]],
            ([*pair, *values] for pair, values in rows.items()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["episodes", "rules", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    build(args.episodes, args.rules, args.out)
