"""Audit the frozen T2 game and measure paired evidence in complete MathDial sessions."""

import argparse
import csv
import functools
import gzip
import json
import operator
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, pairwise
from math import prod, sqrt
from pathlib import Path
from statistics import fmean

from eduplan_v3.build import clean, native_case
from eduplan_v3.engine import apply, end, launch

BUDGETS = (10, 12, 30, 50, 100)


def scan(t, h, *, long_first=False):
    """Read types, catalogue indices and acceptance. Never read the question or replies."""
    options = t["catalog"]
    diagnoses = [j for j, row in enumerate(options) if "diagnosis" in row]
    tutors = [j for j, row in enumerate(options) if "tutor" in row]
    if long_first:
        diagnoses.sort(key=lambda i: -len(options[i]["diagnosis"]))
    s = launch(t, h)
    pos = 0
    while not end(s):
        remaining = diagnoses if not s["accepted"] else tutors
        choice = remaining[pos]
        if apply(t, s, choice) == "progress":
            remaining.remove(choice)
            pos = 0
        else:
            pos += 1
    return int(s["progress"] == 1), s["step"], s["progress"]


def distribution(d, n):
    """Exact required-budget distribution under uniform random fixed priorities."""
    sizes = (d, *range(n, 0, -1))
    ways = Counter({0: 1})
    for count in sizes:
        update = Counter()
        for steps, w in ways.items():
            for j in range(1, count + 1):
                update[steps + j] += w
        ways = update
    return {k: Fraction(v, prod(sizes)) for k, v in ways.items()}


def save(f, rows):
    with f.open("w", newline="") as dest:
        w = csv.DictWriter(dest, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def frozen(tasks, episodes, out):
    stats = defaultdict(list)
    for t in tasks:
        d = sum("diagnosis" in item for item in t["catalog"])
        n = len(t["catalog"]) - d
        assert d == 4 and n + 1 == len(t["private"]["order"])
        dist = distribution(d, n)
        assert max(dist) == d + n * (n + 1) // 2 and sum(dist.values()) == 1
        for h in BUDGETS:
            stats["catalog_scan", h].append(scan(t, h)[0])
            stats["long_diagnosis_scan", h].append(scan(t, h, long_first=True)[0])
            stats["random_priority_expectation", h].append(
                float(sum(w for steps, w in dist.items() if steps <= h))
            )
            stats["guaranteed_even_worst_order", h].append(int(max(dist) <= h))
    logs = defaultdict(dict)
    ids = {t["id"] for t in tasks}
    with gzip.open(episodes) as f:
        for line in f:
            r = json.loads(line)
            if r["track"] != 2:
                continue
            group = logs[r["policy"], r["h"]]
            assert r["id"] not in group
            group[r["id"]] = r["summary"]
    assert len(logs) == 65
    for key, records in logs.items():
        assert set(records) == ids
        stats[key] = [r["GSR"] for r in records.values()]
    save(
        out / "T2_budgets.csv",
        [
            {
                "method": m,
                "h": h,
                "tasks": len(xs),
                "success_or_expectation": sum(xs),
                "gsr": fmean(xs),
                "first_pass": sum(r["FirstPass"] for r in logs[m, h].values())
                if (m, h) in logs
                else "",
            }
            for (m, h), xs in sorted(stats.items())
        ],
    )


def terms(text):
    return Counter(re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower()))


def similarity(a, b):
    a, b = terms(a), terms(b)
    return sum(v * b[k] for k, v in a.items()) / sqrt(
        max(1, sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    )


def pairing(a, b, x, y):
    gap = (similarity(a, x) + similarity(b, y)) - (similarity(a, y) + similarity(b, x))
    return 1 if gap > 0 else 0 if gap < 0 else 0.5


def exchanges(conv):
    parts = conv.split("|EOM|")
    for a, b in pairwise(parts):
        if not (a.startswith("Teacher:") and b.startswith("Student:")):
            continue
        label = re.match(r"^Teacher:\s*\((\w+)\)", a)
        yield (
            label[1] if label else "unknown",
            clean(re.sub(r"^Teacher:\s*(?:\(\w+\))?", "", a)),
            clean(b[8:]),
        )


def native(tasks, path, out):
    records = defaultdict(list)
    with gzip.open(path) as f:
        for line in f:
            raw = json.loads(line)
            match = native_case(raw)
            if not match:
                continue
            k, view, ref = match
            seq = list(exchanges(ref["dialogue"]))
            records[k, view["student_work"]].append(
                (seq, clean(ref["diagnosis"]), raw["metadata"]["self-correctness"])
            )
    support = Counter()
    counts = Counter()
    for t in tasks:
        key = t["unit"], t["public"]["student_work"]
        target = t["private"]["order"]
        label = t["catalog"][target[0]]["diagnosis"]
        texts = [t["catalog"][i]["tutor"] for i in target[1:]]
        selected = []
        for seq, diag, y in records[key]:
            if diag != label:
                continue
            indices = []
            for j, (tag, a, b) in enumerate(seq):
                if tag in ("generic", "telling") or len(a) <= 8 or not b:
                    continue
                if a in [seq[i][1] for i in indices]:
                    continue
                indices.append(j)
            if [seq[i][1] for i in indices] == texts and [
                seq[i][2] for i in indices
            ] == t["private"]["replies"]:
                selected.append((indices, len(seq), str(y)))
        assert len(selected) == 1
        idx, n, y = selected[0]
        counts["self-report " + y] += 1
        counts["first retained exchange skips opening"] += int(idx[0] > 0)
        counts["missing interior exchange"] += int(
            any(b > a + 1 for a, b in pairwise(idx))
        )
        counts["ends before last exchange"] += int(idx[-1] < n - 1)
        counts["more than one recorded dialogue"] += int(len(records[key]) > 1)
        counts["multiple distinct descriptions"] += int(
            len({z[1] for z in records[key]}) > 1
        )
        counts["diagnosis length first correct"] += int(
            max(
                [i for i, row in enumerate(t["catalog"]) if "diagnosis" in row],
                key=lambda i: len(t["catalog"][i]["diagnosis"]),
            )
            == target[0]
        )
        counts["complete"] += 1
    pairs = defaultdict(list)
    units = {t["unit"] for t in tasks}
    for (key, work), recs in records.items():
        support["question and work"] += 1
        support["multiple sessions"] += int(len(recs) > 1)
        support["different recorded outcomes"] += int(
            len({y for _, _, y in recs if y}) > 1
        )
        for (left, _, _), (right, _, _) in combinations(recs, 2):
            for step in range(min(len(left), len(right)) - 1):
                la, a, s = left[step]
                lb, b, t = right[step]
                if la != lb:
                    continue
                ax, x, _ = left[step + 1]
                by, y, _ = right[step + 1]
                if "unknown" in (la, ax, by):
                    continue
                pairs[key].append(
                    (
                        step,
                        int(ax != by),
                        int(a == b),
                        int(s == t),
                        pairing(a, b, x, y),
                        pairing(s, t, x, y),
                        pairing(a + " " + s, b + " " + t, x, y),
                    )
                )
    result = []
    for split in ("all", "T2", "outside_T2"):
        for stage in ("all", "first", "later"):
            for same in (False, True):
                grouped = {
                    k: [
                        x
                        for x in rows
                        if (stage == "all" or (stage == "first") == (x[0] == 0))
                        and (not same or x[2])
                    ]
                    for k, rows in pairs.items()
                    if split == "all" or (split == "T2") == (k in units)
                }
                grouped = {k: rows for k, rows in grouped.items() if rows}
                flat = functools.reduce(operator.iadd, grouped.values(), [])
                if not flat:
                    continue
                result.append(
                    dict(
                        split=split,
                        stage=stage,
                        identical_teacher_text=same,
                        questions=len(grouped),
                        pairs=len(flat),
                        act_changes=sum(x[1] for x in flat),
                        same_reply=sum(x[3] for x in flat),
                        **{
                            k: fmean(
                                fmean(x[j] for x in rows) for rows in grouped.values()
                            )
                            for k, j in [
                                ("teacher_only", 4),
                                ("reply_only", 5),
                                ("teacher_and_reply", 6),
                            ]
                        },
                    )
                )
    save(out / "T2_pairs.csv", result)
    (out / "T2_support.json").write_text(
        json.dumps({"bank": counts, "source": support}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "episodes", "mathdial", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    tasks = [json.loads(line) for line in a.bank.read_text().splitlines()]
    native(tasks, a.mathdial, a.out)
    frozen(tasks, a.episodes, a.out)
