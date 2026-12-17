"""Render all paper tables from verified traces only (use the same directory as design.json)."""

import json, csv, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from statistics import fmean
import numpy as np
from eduplan_v3.archive import load
from eduplan_v3.jobs import lockid
from eduplan_v3.engine import C

root = Path("run")
target = Path("tables")
target.mkdir(exist_ok=True)
A = C["controllers"]
B = C["controls"]
H = C["horizons"]
K = (1, 2, 3)
N = C["n_main"]
NH = C["n_horizon"]


def write(name, head, rows):
    with (target / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(head)
        cw.writerows(rows)


def rawrows(name, rows):
    head = list(dict.fromkeys(k for row in rows for k in row))
    write(name, head, [[r.get(k) for k in head] for r in rows])


def avg(rows, m):
    x = [r[m] for r in rows if r.get(m) is not None]
    return fmean(x) if x else None


def f(x):
    return "NA" if x is None else f"{x:.4f}"


def val(r, ms):
    return [f(avg(r, m)) for m in ms.split()]


def boot(x, y):
    assert len(x) == len(y)
    d = np.array(x) - np.array(y)
    g = np.random.default_rng(C["seed"])
    draws = g.choice(d, size=(10000, len(d))).mean(axis=1)
    return [float(d.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def rankkey(z):
    return hashlib.sha256(f"42/{z['id']}/{z['policy']}".encode()).hexdigest()


def verify_ledger():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    meta = json.loads((root / "verified.json").read_text())
    assert meta["run_version"] == lockid()
    for stem in ("episode", "receipt"):
        assert (
            meta[stem + "_sha256"]
            == hashlib.sha256((root / (stem + "s.jsonl.gz")).read_bytes()).hexdigest()
        )
    return meta


def summarize():
    meta = verify_ledger()
    assert meta["live"] == 37800 and meta["rules"] == 16800
    tasks = {
        x["id"]: x
        for k in K
        for x in [
            json.loads(y) for y in Path(f"bank/T{k}.jsonl").read_text().splitlines()
        ]
    }
    sets = defaultdict(list)
    outcomes = []
    trace_index = {}
    failure_stats = defaultdict(Counter)
    for t in load(root / "episodes.jsonl.gz"):
        k = t["track"]
        a = t["policy"]
        i = int(t["id"].split("-")[-1])
        h = t["h"]
        row = dict(
            track=k,
            id=t["id"],
            index=i,
            policy=a,
            h=h,
            group=t["group"],
            main=int(h == C["main_budget"][str(k)]),
            sweep=int(h in H and i < NH),
            **t["summary"],
            expanded=t["expanded"],
            calls=len(t["requests"]),
            tokens=sum(q["tokens"] for q in t["requests"]),
            malformed=sum(q["malformed"] for q in t["requests"]),
        )
        for req in t["requests"]:
            count = failure_stats[k, a, req["trigger"]]
            count["calls"] += 1
            count["retry"] += len(req["hashes"]) - 1
            count["malformed"] += req["malformed"]
        if k == 3:
            task = tasks[t["id"]]
            cnt = Counter(
                r["kc"]
                for r, y in zip(task["catalog"], task["private"]["correct"])
                if y
            )
            row["feasible"] = int(
                all(cnt[q] >= task["public"]["quota"] for q in task["goal"])
            )
            assert not row["GSR"] or row["feasible"]
        if row["main"]:
            sets[k, a, "main"].append(row)
            trace_index[t["id"], a] = [(j["choice"], j["status"]) for j in t["trace"]]
        if row["sweep"]:
            sets[k, a, h].append(row)
        outcomes.append(row)
    assert len(outcomes) == meta["live"] + meta["rules"]
    assert len(set((r["id"], r["policy"], r["h"]) for r in outcomes)) == len(outcomes)
    write(
        "format_by_operation",
        ["Track", "Policy", "Operation", "Logical calls", "Retries", "Invalid"],
        [
            [*key, v["calls"], v["retry"], v["malformed"]]
            for key, v in sorted(failure_stats.items())
        ],
    )
    rawrows("all_episodes", outcomes)
    coverage_grid = []
    for a in A + B:
        for k in K:
            for use in ["main"] + H:
                entries = sets[k, a, use]
                coverage_grid.append(
                    [
                        a,
                        k,
                        use,
                        len(entries),
                        len({u["id"] for u in entries}),
                        hashlib.sha256(
                            ",".join(u["id"] for u in entries).encode()
                        ).hexdigest(),
                    ]
                )
    write(
        "coverage",
        ["Controller", "Track", "Budget", "Episodes", "Unique IDs", "ID digest"],
        coverage_grid,
    )
    groups = []
    sens = []
    s5 = []
    m2 = []
    m3 = []
    diag = []
    perf = []
    coverage = []
    for a in A + B:
        mm = [("Flash" if a in A else "Rule"), a]
        rh = [a]
        for k in K:
            q = sets[k, a, "main"]
            assert len(q) == N and [r["index"] for r in q] == list(range(N))
            mm += val(q, "Overall GSR FirstPass" if k == 2 else "Overall GSR PR")
            score = []
            for h in H:
                z = sets[k, a, h]
                assert [u["id"] for u in z] == [u["id"] for u in q[:NH]]
                score.append(avg(z, "GSR"))
            gain = score[-1] - score[0]
            rh.extend(map(f, (score[0], gain, fmean(score))))
            if a in A:
                s5.append(
                    [
                        k,
                        a,
                        *map(f, (score[0], gain, gain / (H[-1] - H[0]), fmean(score))),
                    ]
                )
            sens.append([k, a, *[v for h in H for v in val(sets[k, a, h], "GSR PR")]])
            for g in sorted({r["group"] for r in q}):
                z = [r for r in q if r["group"] == g]
                groups.append([k, a, g, len(z), *val(z, "Overall GSR PR")])
            perf.append(
                [
                    k,
                    a,
                    *val(
                        q,
                        "Overall GSR PR Steps Valid calls tokens expanded malformed Unique",
                    ),
                ]
            )
            if k == 3:
                for mode in [0, 1]:
                    z = [r for r in q if r["feasible"] == mode]
                    coverage.append([a, mode, len(z), *val(z, "Overall GSR PR")])
            diag.append(
                [
                    k,
                    a,
                    sum(t["Hits"] for t in q),
                    sum(t["Opportunity"] for t in q),
                    sum(t["Opportunity"] > 0 for t in q),
                    *val(q, "Recovery Repeat"),
                ]
            )
        m2.append(mm)
        m3.append(rh)
    write(
        "Table2",
        [
            "Backbone",
            "Controller",
            "T1 Overall",
            "T1 GSR",
            "T1 PR",
            "T2 Overall",
            "T2 GSR",
            "T2 FirstPass",
            "T3 Overall",
            "T3 GSR",
            "T3 PR",
        ],
        m2[:9],
    )
    write(
        "Table3",
        ["Controller"]
        + [f"T{k} {metric}" for k in K for metric in ("Early", "Gain", "AUC-H")],
        m3[:9],
    )
    write(
        "Rules",
        [
            "Backbone",
            "Controller",
            "T1 Overall",
            "T1 GSR",
            "T1 PR",
            "T2 Overall",
            "T2 GSR",
            "T2 FirstPass",
            "T3 Overall",
            "T3 GSR",
            "T3 PR",
        ],
        m2[9:],
    )
    write(
        "Rule_horizons",
        ["Controller"]
        + [f"T{k} {metric}" for k in K for metric in ("Early", "Gain", "AUC-H")],
        m3[9:],
    )
    write(
        "TableS5",
        ["Track", "Controller", "Early", "Gain", "Eff", "AUC-H"],
        sorted(s5, key=lambda z: (z[0], A.index(z[1]))),
    )
    write(
        "subgroups",
        ["Track", "Controller", "Group", "N", "Overall", "GSR", "PR"],
        groups,
    )
    write(
        "interactions",
        [
            "Track",
            "Controller",
            "Overall",
            "GSR",
            "PR",
            "Steps",
            "Valid",
            "Requests",
            "Logical tokens",
            "Expanded",
            "Malformed",
            "Unique",
        ],
        perf,
    )
    write(
        "budget_grid",
        ["Track", "Controller"] + [f"H{h} {m}" for h in H for m in ["GSR", "PR"]],
        sens,
    )
    write(
        "T3_feasibility",
        ["Controller", "Feasible", "N", "Overall", "GSR", "PR"],
        coverage,
    )
    write(
        "error_recovery",
        [
            "Track",
            "Controller",
            "Recovered",
            "Opportunities",
            "Eligible episodes",
            "Recovery",
            "Repeated",
        ],
        diag,
    )
    for k, metrics in [
        (1, "ConsSat Useful"),
        (2, "MisAcc RemMatch FirstPass Recovery"),
        (3, "ItemGain Recovery Incorrect Stale"),
    ]:
        write(
            "TableS" + str(k + 1),
            ["Controller"] + metrics.split(),
            [[a, *val(sets[k, a, "main"], metrics)] for a in A],
        )
    contrasts = []
    for k in K:
        for a, b in [
            ("PlanExec", "Blind"),
            ("Event", "Open"),
            ("Reflexion", "ReAct"),
            ("ToT", "Repair"),
            ("LATS", "ToT"),
            ("Repair", "Greedy"),
            ("ReAct", "Open"),
            ("Repair", "Open"),
            ("LATS", "Repair"),
            ("ReAct", "Greedy"),
        ]:
            for m in ("GSR", "Overall", "PR"):
                x, y = sets[k, a, "main"], sets[k, b, "main"]
                assert [v["id"] for v in x] == [v["id"] for v in y]
                contrasts.append(
                    [k, a, b, m, N, *map(f, boot([r[m] for r in x], [r[m] for r in y]))]
                )
    write(
        "paired_95",
        ["Track", "A", "B", "Metric", "N", "A minus B", "2.5%", "97.5%"],
        contrasts,
    )
    # Sensitivity analysis uses observed endpoints only. Never credited for writing text.
    sens = []
    for k in K:
        for w in (0, 0.25, 0.5, 0.75, 1):
            scores = {
                a: (1 - w) * avg(sets[k, a, "main"], "Overall")
                + w * avg(sets[k, a, "main"], "PR")
                for a in A
            }
            for a in A:
                sens.append(
                    [
                        k,
                        w,
                        a,
                        f(scores[a]),
                        1 + sum(x > scores[a] for x in scores.values()),
                    ]
                )
    write(
        "score_sensitivity",
        ["Track", "Terminal PR weight", "Controller", "Mixture", "Rank"],
        sens,
    )
    selected = []
    t4 = []
    t7 = []
    s6 = []
    reasons = {
        "invalid": "invalid choices",
        "duplicate": "repeats",
        "progress": "advances",
        "prerequisite": "prerequisite misses",
        "diagnosis_mismatch": "diagnosis-stage misses",
        "turn_mismatch": "out-of-order turns",
        "off_path": "off-path choices",
        "saturated": "excess successes",
        "incorrect": "incorrect attempts",
    }
    for k in K:
        taken = set()
        for j in range(4):
            eligible = [
                r
                for a in A
                for r in sets[k, a, "main"]
                if r["GSR"] == int(not j) and r["id"] not in taken
            ]
            row = min(eligible, key=rankkey)
            taken.add(row["id"])
            a = row["policy"]
            id_ = f"T{k}-" + ("S" if j == 0 else "F" + str(j))
            tr = trace_index[row["id"], a]
            c = Counter(v for _, v in tr)

            def phrase(r, n):
                label = reasons[r]
                if n == 1:
                    label = (
                        label.replace("misses", "miss")
                        if label.endswith("misses")
                        else label.replace("successes", "success")
                        if label.endswith("successes")
                        else label.removesuffix("s")
                    )
                return str(n) + " " + label

            reasons_used = ", ".join(phrase(r, c[r]) for r in c)
            short = reasons_used
            if len(short) > 68:
                short = ", ".join(phrase(r, n) for r, n in c.most_common(2))
            t4.append([id_, a, f"{len(tr)}/{row['PR']:.3f}", short])
            t7.append([id_, a, len(tr), f(row["PR"]), reasons_used])
            s6.append(
                [id_ + " / " + row["id"], a, "GSR " + str(row["GSR"]), reasons_used]
            )
            selected.append(
                dict(
                    case=id_,
                    task_id=row["id"],
                    controller=a,
                    track=k,
                    h=row["h"],
                    steps=tr,
                )
            )
    write("Table4", ["Case", "Controller", "Steps/PR", "Observed pattern"], t4)
    write("Table7", ["Case", "Controller", "Steps", "PR", "Step counts"], t7)
    write("TableS6", ["Case / Task ID", "Controller", "Outcome", "Step counts"], s6)
    (target / "case_selection.json").write_text(json.dumps(selected, indent=2))
    write(
        "TableS1",
        ["Controller", "Execution mechanism"],
        [
            [
                "Open",
                "One initial Flash ordering, executed cyclically without feedback.",
            ],
            ["Blind", "A four-step plan uses availability and recent action IDs only."],
            ["ReAct", "Select one action and keep its intent and feedback in history."],
            ["PlanExec", "Replan every four actions with current state and outcomes."],
            ["Event", "Replan on failure, public change or queue exhaustion."],
            [
                "Reflexion",
                "Reflect on failed steps and retain three verbal corrections.",
            ],
            [
                "Repair",
                "Filter one initial ranking by constraints and current rejections.",
            ],
            ["ToT", "Propose and score paths, retaining two at each of three depths."],
            ["LATS", "Run 24 UCT simulations with value calls and failure reflection."],
        ],
    )
    write(
        "Table5",
        ["Track", "Source", "Construction"],
        [
            [
                "T1",
                "MOOCCubeX",
                "Positive prerequisite edges and controlled resource changes.",
            ],
            [
                "T2",
                "MathDial",
                "Within-dialogue diagnosis and tutor-turn reconstruction.",
            ],
            [
                "T3",
                "XES3G5M",
                "Prefix-based KC selection and held-out response replay.",
            ],
        ],
    )
    write(
        "Table6",
        ["Public action", "Transition", "Credit condition"],
        [
            [
                "Select lesson",
                "Check prerequisite edges",
                "New required concept.",
            ],
            [
                "Choose diagnosis",
                "Check case reference",
                "Matching diagnosis.",
            ],
            [
                "Choose tutor turn",
                "Check turn and reveal reply on match",
                "Next recorded turn in order.",
            ],
            [
                "Select exercise",
                "Reveal recorded response once",
                "Correct item below KC quota.",
            ],
            ["Repeat or invalid", "Consume a step", "No additional credit."],
        ],
    )
    write(
        "Table1",
        ["Capability", "Static task", "Generic planning task", "EduPlanBench"],
        [
            ["Educational grounding", "Yes", "Task-dependent", "All three tracks"],
            ["Sequential decisions", "No", "Yes", "All three tracks"],
            ["State updates", "Task-dependent", "Yes", "All three tracks"],
            ["Prerequisite constraints", "Task-dependent", "Task-dependent", "T1"],
            ["Outcome feedback", "No", "Task-dependent", "T1--T3"],
            ["Replanning", "No", "Task-dependent", "Policy-dependent"],
            ["Learning effects", "Task-dependent", "Task-dependent", "Not estimated"],
            ["Dropout risk", "Task-dependent", "Task-dependent", "Not estimated"],
        ],
    )


if __name__ == "__main__":
    summarize()
