"""Descriptive paths for intact papers differing in precisely one relevant mark."""

from collections import defaultdict
from dataclasses import asdict
from itertools import combinations


def matched(rows, labels):
    grouped = defaultdict(list)
    for t, logs in rows:
        grouped[t.request].append((t, logs))
    pairs = []
    examples = {}
    for req, group in grouped.items():
        tags = labels[req.module.course]
        for (a, x), (b, y) in combinations(group, 2):
            left = dict((*a.old, *zip(req.cases, a.marks, strict=True)))
            right = dict((*b.old, *zip(req.cases, b.marks, strict=True)))
            diff = [j for j in left if left[j] != right[j]]
            if len(diff) != 1:
                continue
            j = diff[0]
            if left[j] == 0:
                a, b, x, y = b, a, y, x
            history = j in req.past
            kind = "prior" if history else "current"
            name = req.module.name
            row = {
                "agenda": name,
                "source": kind,
                "diagnostic": j,
                "cue": tags[j - 1]["cue"],
            }
            for mode in ("adaptive", "defer", "fixed"):
                good, bad = x[mode], y[mode]
                seen = (
                    0
                    if history
                    else next(i for i, s in enumerate(good, 1) if j in dict(s.revealed))
                )
                change = next(
                    (
                        k
                        for k, (s, r) in enumerate(zip(good, bad, strict=True), 1)
                        if s.case != r.case
                    ),
                    0,
                )
                if change and change <= seen:
                    raise RuntimeError("Decision anticipates hidden grade")
                row[mode + "_seen"] = seen
                row[mode + "_change"] = change
                for label, log in (("correct", good), ("error", bad)):
                    case = log[change - 1].case if change else None
                    row[mode + "_" + label] = case
                    row[mode + "_" + label + "_cue"] = (
                        tags[case - 1]["cue"] if case else ""
                    )
            pairs.append(row)
            key = name + " / " + kind
            if (
                key not in examples
                and row["adaptive_change"] == row["adaptive_seen"] + 1
            ):
                examples[key] = dict(
                    **row,
                    cues={j: tags[j - 1]["cue"] for j in (*req.past, *req.cases)},
                    papers=[
                        {"old": t.old, "steps": [asdict(s) for s in logs["adaptive"]]}
                        for t, logs in ((a, x), (b, y))
                    ],
                )
    return pairs, examples
