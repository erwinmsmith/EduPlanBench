"""Make the thirteen paper tables from a complete, paired replay."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

from scipy.stats import t as student_t

from .paper_run import CONTROLLERS, RULES

N = {1: 971, 2: 300, 3: 300}
BUDGETS = (1, 2, 3, 4)
MEASURES = {
    1: ("AUP", "End", "Any"),
    2: ("AUP", "End", "Own"),
    3: ("AUG", "Gain", "Pos"),
}
DIAGNOSTICS = {
    1: ("Check", "Apply"),
    2: ("Own", "AllMath", "Revisit", "Mixed"),
    3: ("Joint", "Bridge", "Refocus", "Wrong"),
}
METHODS = (
    "Serve the first feasible objective, learner or queue in the initial model ranking.",
    "Move served priorities to the end of the agenda after each decision.",
    "Return to failed checks or applications, stalled learner work or skills just missed.",
    "Prefer transfers, immediate handouts or practice with nonnegative public gain.",
    "Optimize locally around the first feasible priority, pupil or overlapping skill set.",
    "Allocate shared slots, estimate reachable handouts or compare contingent two-step practice plans.",
    "Ask Flash to choose online with available history and previously earned work.",
    "Use online selection with restricted evidence and its corresponding action menu.",
    "Ask Flash to arbitrate distinct Focus and Horizon proposals in the current state.",
)


def save(out, name, fields, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for row in rows:
            if len(row) != len(fields):
                raise ValueError(name)
            w.writerow(row)


def folder(path, q, t):
    return (path if q == 4 else path / f"Q{q}") / "full" / f"T{t}"


def load(path, q, t, modes, n):
    root = folder(path, q, t)
    files = sorted(root.glob("*.json.gz"))
    if len(files) != n:
        raise ValueError(f"{root}: expected {n}, got {len(files)}")
    expected = [(m, k) for m in modes for k in (range(2) if t == 3 else [None])]
    for i, p in enumerate(files, 1):
        with gzip.open(p) as f:
            d = json.load(f)
        if (d["id"], d["track"]) != (i, t) or p.name != f"{i:04}.json.gz":
            raise ValueError(p)
        if [(r["mode"], r.get("tape")) for r in d["runs"]] != expected:
            raise ValueError(p)
        if (
            len(
                {
                    (r["size"], r["h"], r.get("owner"), r.get("unit"), r.get("prior"))
                    for r in d["runs"]
                }
            )
            != 1
        ):
            raise ValueError(p)
        yield d


def measure(t, r):
    log = r["log"]
    h = r["h"]
    size = r["size"]
    if len(log) > h or (t != 2 and len(log) != h):
        raise ValueError("Replay length mismatch")
    end = log[-1]["count"] if log else 0
    area = (sum(x["count"] for x in log) + (h - len(log)) * end) / max(1, h)
    a = Counter(
        events=len(log),
        calls=sum(len(x["calls"]) if "calls" in x else int(bool(x["key"])) for x in log)
        + sum(e["event"] == "call" for e in r.get("setup", ())),
        invalid=sum(x.get("invalid", int(x.get("idx", 0) is None)) for x in log),
    )
    if t == 1:
        for x in log:
            for y in x["actions"]:
                k = y["stage"]
                a[k] += 1
                a[k + "_pass"] += y["mark"]
        if end != a["transfer_pass"] or not 0 <= end <= size:
            raise ValueError("Invalid transfers")
        third = int(end > 0)
    elif t == 2:
        for y in r["scores"]:
            for k in (
                "student",
                "independent",
                "mixed",
                "complete",
                "multistage",
                "earlier",
                "assisted",
                "guided",
            ):
                a[k] += y[k]
            a["revisit"] += int(y["endpoint"] == "reconstruction")
        if end != a["complete"] or size != len(r["scores"]):
            raise ValueError("Invalid handouts")
        third = a["student"]
    else:
        known = set()
        for j, x in enumerate(log):
            skills = frozenset(x["skills"])
            if len(skills) == 2:
                a["joint"] += 1
                a["bridge"] += int(any(k != skills and bool(k & skills) for k in known))
                known.add(skills)
            if j and not log[j - 1]["mark"]:
                a["after_wrong"] += 1
                a["refocus"] += int(bool(skills.intersection(log[j - 1]["skills"])))
            a["wrong"] += 1 - x["mark"]
        if not math.isclose(sum(x["increment"] for x in log), end, abs_tol=1e-12):
            raise ValueError("Inconsistent gain")
        if size == 0:
            if log:
                raise ValueError("Missing assessment")
            return None, a
        area, end = area * 100 / size, end * 100 / size
        size = 1
        third = int(end > 0)
    if not math.isfinite(area + end):
        raise ValueError("Non-finite score")
    return (area, end, third, size), a


def summarize(t, rows, c):
    area, end, third, s = map(sum, zip(*rows))
    if t == 1:
        d = [(c["check_pass"], c["check"]), (c["transfer_pass"], c["transfer"])]
    elif t == 2:
        d = [(c[k], s) for k in ("student", "independent", "revisit", "mixed")]
    else:
        d = [
            (c["joint"], c["events"]),
            (c["bridge"], c["joint"]),
            (c["refocus"], c["after_wrong"]),
            (c["wrong"], c["events"]),
        ]
    return (area / s, end / s, third / len(rows) if t == 1 else third / s), [
        x / y if y else None for x, y in d
    ]


def paired(a, b):
    """Ratio contrast with a cluster sandwich standard error and t interval."""
    if set(a) != set(b):
        raise ValueError("Mismatched clusters")
    diff = []
    for k, (x, w) in a.items():
        y, v = b[k]
        if w != v:
            raise ValueError("Mismatched cluster weights")
        diff.append((x - y, w))
    n = len(diff)
    den = sum(w for d, w in diff)
    effect = sum(d for d, w in diff) / den
    se = math.sqrt(n / (n - 1) * sum((d - effect * w) ** 2 for d, w in diff)) / den
    z = student_t.ppf(0.975, n - 1) * se
    p = 2 * student_t.sf(abs(effect / se), n - 1) if se else float(effect == 0)
    return [n, effect, effect - z, effect + z, p]


def adjust(rows):
    # Holm family within track and budget, including the rule controls if present.
    prev = 0
    for i, r in enumerate(sorted(rows, key=lambda r: r[-1])):
        prev = max(prev, min(1.0, r[-1] * (len(rows) - i)))
        r.append(prev)


def case(t, i, r, x, c):
    if not x or not r["log"] or not r["size"]:
        return
    v = x[1]
    if t < 3 and v not in (0, r["size"]) or t == 3 and v == 0:
        return
    ident = f"T{t}-{i:04}" + (f".{r['tape']}" if t == 3 else "")
    key = hashlib.sha256((ident + "|" + r["mode"]).encode()).hexdigest()
    if t == 1:
        detail = f"Checks {c['check_pass']} of {c['check']}, applications {c['transfer_pass']} of {c['transfer']}"
        brief = f"Checks {c['check']}, applications {c['transfer']}"
    elif t == 2:
        n = sum(len(s["added"]) for s in r["log"])
        questions = sum(
            bool(s["move"] and s["move"]["method"] == "ask") for s in r["log"]
        )
        detail = (
            f"Questions {questions}, additions {n}, learner conclusions {c['student']}"
        )
        brief = f"Additions {n}, deliveries {c['complete']}"
    else:
        detail = f"Joint {c['joint']}, cross-pair moves {c['bridge']}, incorrect {c['wrong']}"
        brief = f"Joint {c['joint']}, incorrect {c['wrong']}"
    val = f"{v}/{r['size']}" if t != 3 else f"{v:+.4f} pp"
    return key, v > 0, ident, r["mode"], len(r["log"]), val, brief, detail


def examples(out, samples):
    main = []
    app = []
    sup = []
    for t in N:
        selected = set()
        for positive, maxn in [(True, 1), (False, 3)]:
            n = 0
            for _, ok, i, m, h, v, b, d in sorted(samples[t]):
                if ok != positive or i.split(".")[0] in selected:
                    continue
                n += 1
                selected.add(i.split(".")[0])
                label = f"T{t}-" + ("S" if ok else f"F{n}")
                main.append([label, m, f"{h} ({v})", b])
                app.append([label, m, h, v, d])
                sup.append([label + " / " + i, m, v, d])
                if n == maxn:
                    break
            if n != maxn:
                raise ValueError("Insufficient cases")
    save(
        out,
        "Table4",
        ["Case", "Controller", "Steps (result)", "Observed pattern"],
        main,
    )
    save(out, "Table7", ["Case", "Controller", "Steps", "Result", "Trace counts"], app)
    save(out, "TableS6", ["Case / Unit", "Controller", "Result", "Trace counts"], sup)


def descriptive(out, controllers=CONTROLLERS, methods=METHODS):
    save(
        out,
        "Table1",
        ["Capability", "Static exercise", "Generic planner", "EduPlanBench"],
        [
            ["Educational content", "Yes", "Task dependent", "All tracks"],
            ["Repeated allocation", "No", "Yes", "All tracks"],
            ["State updates", "Task dependent", "Yes", "All tracks"],
            ["Linked objectives", "Task dependent", "Task dependent", "All tracks"],
            ["Response source", "Single answer", "Task dependent", "Logs or KT"],
            ["Replanning", "No", "Policy dependent", "Policy dependent"],
            [
                "Learning transitions",
                "Task dependent",
                "Task dependent",
                "Fitted in T3",
            ],
            [
                "Outcome measure",
                "Answer quality",
                "Task reward",
                "Supported work or gain",
            ],
        ],
    )
    save(
        out,
        "Table5",
        ["Track", "Source", "Construction"],
        [
            [
                "T1",
                "MOOCCubeX",
                "Link errors to contrasts, checks and later applications across dated assignments.",
            ],
            [
                "T2",
                "MathDial",
                "Group exchanges on the same draft and validate learner-specific handouts.",
            ],
            [
                "T3",
                "XES3G5M",
                "Fit practice transitions and reserve the last joint forms of each target pair.",
            ],
        ],
    )
    save(
        out,
        "Table6",
        ["Action", "Transition", "Credit condition"],
        [
            ["Check", "Bind a comparison to an error.", "Pass licenses later use."],
            [
                "Apply",
                "Use a verified check.",
                "Correct application closes the error once.",
            ],
            ["Ask", "Advance assigned work.", "Evidence alone earns no handout."],
            [
                "Teach",
                "Update a personal proof.",
                "Supported delivery still valid at the deadline.",
            ],
            ["Practice", "Update shared skills.", "Expected change on reserved forms."],
        ],
    )
    save(
        out,
        "TableS1",
        ["Controller", "Execution mechanism"],
        zip(controllers, methods, strict=True),
    )


def build(path, out, rules=None, *, controllers=CONTROLLERS, methods=METHODS):
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    diag = {}
    details = []
    pairs = []
    samples = defaultdict(list)
    quality = []
    groups = []
    for t, n in N.items():
        modes = controllers + (RULES[t] if rules else ())
        fixed = {}
        for q in reversed(BUDGETS):
            totals = defaultdict(Counter)
            rows = defaultdict(list)
            cluster = defaultdict(dict)
            for root, labels in [(path, controllers)] + (
                [(rules, RULES[t])] if rules else []
            ):
                statuses = Counter()
                for d in load(root, q, t, labels, n):
                    i = d["id"]
                    statuses[d["quality"]] += 1
                    for r in d["runs"]:
                        m = r["mode"]
                        owner = r.get("owner", i)
                        size, h, rid = fixed.setdefault(
                            i,
                            (r["size"], r["h"], (owner, r.get("unit"), r.get("prior"))),
                        )
                        if (size, (h * q + 3) // 4, rid) != (
                            r["size"],
                            r["h"],
                            (owner, r.get("unit"), r.get("prior")),
                        ):
                            raise ValueError("Panel changed")
                        x, c = measure(t, r)
                        totals[m].update(c)
                        if x is None:
                            continue
                        rows[m].append(x)
                        a = cluster[m].setdefault(owner, [0, 0])
                        a[0] += x[1]
                        a[1] += x[3]
                        if q == 4 and m in controllers:
                            record = case(t, i, r, x, c)
                            if record:
                                samples[t].append(record)
                        if q == 4 and t == 1:
                            groups.append((r["panel"], m, x[1], x[3]))
                quality.append(
                    [
                        t,
                        25 * q,
                        "rule" if labels == RULES[t] else "Flash",
                        *[
                            statuses[k]
                            for k in ("ok", "partial", "invalid", "forced", "rule")
                        ],
                    ]
                )
            for m in modes:
                r = rows[m]
                c = totals[m]
                v, d = summarize(t, r, c)
                scores[t, m, q] = v
                if q == 4:
                    diag[t, m] = d
                details.append(
                    dict(
                        track=t,
                        budget=25 * q,
                        mode=m,
                        scored=len(r),
                        denominator=sum(x[3] for x in r),
                        numerator=sum(x[1] for x in r),
                        **c,
                    )
                )
            family = [
                [t, 25 * q, m, l, *paired(cluster[m], cluster[l])]
                for m, l in combinations(modes, 2)
            ]
            adjust(family)
            pairs.extend(family)
    save(
        out,
        "paired",
        [
            "Track",
            "Budget",
            "A",
            "B",
            "Clusters",
            "A-B",
            "Low95",
            "High95",
            "p",
            "Holm",
        ],
        pairs,
    )
    save(
        out,
        "agenda",
        ["Track", "Budget", "Group", "OK", "Partial", "Invalid", "Forced", "Rule"],
        quality,
    )
    fields = list(dict.fromkeys(k for d in details for k in d))
    save(out, "counts", fields, ([d.get(k, "") for k in fields] for d in details))
    panel = defaultdict(Counter)
    for p, m, x, w in groups:
        panel[p, m].update(transfers=x, capacity=w, courses=1)
    save(
        out,
        "panels",
        ["Panel", "Controller", "Courses", "Transfers", "Capacity", "End"],
        (
            [
                p,
                m,
                r["courses"],
                r["transfers"],
                r["capacity"],
                r["transfers"] / r["capacity"] if r["capacity"] else None,
            ]
            for (p, m), r in sorted(panel.items())
        ),
    )

    def grid(t, m):
        return [scores[t, m, q][1] for q in BUDGETS]

    def horizon(t, m):
        y = grid(t, m)
        return [y[0], y[-1] - y[0], fmean(y)]

    def summary(t, m):
        b, delta, mu = horizon(t, m)
        return [t, m, b, delta, delta / 0.75, mu]

    save(
        out,
        "budget_grid",
        ["Track", "Controller", "Unit", "B25", "B50", "B75", "B100"],
        (
            [t, m, "pp" if t == 3 else "ratio", *grid(t, m)]
            for t in N
            for m in controllers + (RULES[t] if rules else ())
        ),
    )
    save(
        out,
        "Table2",
        ["Backbone", "Controller", *[f"T{t} {k}" for t in N for k in MEASURES[t]]],
        (["Flash", m, *[x for t in N for x in scores[t, m, 4]]] for m in controllers),
    )
    save(
        out,
        "Table3",
        ["Controller", *[f"T{t} {k}" for t in N for k in ("Early", "Change", "Mean4")]],
        ([m, *[x for t in N for x in horizon(t, m)]] for m in controllers),
    )
    for t in N:
        save(
            out,
            f"TableS{t + 1}",
            ["Controller", *DIAGNOSTICS[t]],
            ([m, *diag[t, m]] for m in controllers),
        )
    save(
        out,
        "TableS5",
        ["Track", "Controller", "Early", "Change", "Eff", "Mean4"],
        (summary(t, m) for t in N for m in controllers),
    )
    descriptive(out, controllers, methods)
    examples(out, samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rules", type=Path)
    args = p.parse_args()
    build(args.episodes, args.out, args.rules)
