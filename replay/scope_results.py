"""Produce paired scope tables from checked replay outputs. No API or identifying output."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from eduplan_v3.clinic.audit import PANELS, POLICIES
from eduplan_v3.clinic.census import DELAYS, check
from eduplan_v3.clinic.flash import PANEL, REPAIR, C, filename, jobs, read, version


def save(file, rows):
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def paired(view, panel, cohort, rows):
    a = "adaptive_gsr"
    for m in POLICIES:
        score = m + "_gsr"
        diffs = Counter()
        for r in rows:
            # The earlier panels reused some cohort names. IDs are panel-local.
            diffs[r["panel"], r["student"]] += int(r[a]) - int(r[score])
        count = sum(int(r[score]) for r in rows)
        n = sum(int(r["cases"]) for r in rows)
        hits = sum(int(r[m + "_pr"]) for r in rows)
        yield {
            "view": view,
            "panel": panel,
            "group": cohort,
            "method": m,
            "students": len(diffs),
            "tasks": len(rows),
            "success": count,
            "gsr": count / len(rows),
            "cases": n,
            "hits": hits,
            "pr": hits / n,
            "macro_pr": fmean(int(r[m + "_pr"]) / int(r["cases"]) for r in rows),
            "full_open": sum(r[m + "_packet"] == r["cases"] for r in rows),
            "adaptive_gain": sum(diffs.values()),
            "student_wins": sum(x > 0 for x in diffs.values()),
            "student_ties": sum(x == 0 for x in diffs.values()),
            "student_losses": sum(x < 0 for x in diffs.values()),
            "min_gain_after_one_omission": sum(diffs.values()) - max(diffs.values()),
        }


def offline(root, out):
    rows = []
    for panel in PANELS:
        check(root / panel, panel)
        with (root / panel / "tasks.csv").open() as f:
            rows.extend(dict(r, panel=panel) for r in csv.DictReader(f))
    reports = []
    controls = []
    for v in REPAIR:
        sample = [r for r in rows if r["condition"] == v]
        reports.extend(paired(v, "ALL", "ALL", sample))
        for p, groups in PANELS.items():
            data = [r for r in sample if r["panel"] == p]
            reports.extend(paired(v, p, "ALL", data))
            for g in groups:
                part = [r for r in data if r["cohort"] == g]
                reports.extend(paired(v, p, g, part))
                eq = {m: sum(int(r[m + "_gsr"]) for r in part) for m in POLICIES}
                controls.append(
                    dict(
                        view=v,
                        panel=p,
                        group=g,
                        tasks=len(part),
                        **eq,
                        strict=all(eq["adaptive"] > eq[m] for m in DELAYS),
                    )
                )
    save(out / "paired_scope.csv", reports)
    save(out / "groups.csv", controls)


def score(row):
    n = row["cases"]
    trace = row["trace"]
    hits = sum(t["met"] for t in trace)
    if (
        hits != row["hits"]
        or (hits == n) != bool(row["gsr"])
        or (len(trace) < n) != bool(row["error"])
        or len(trace) > n
    ):
        raise ValueError("Inconsistent outcome")
    # The each-step average holds the last progress after a stopped prefix.
    area = sum((n - i) * int(t["met"]) for i, t in enumerate(trace)) / (n * n)
    return area, row["gsr"], hits / n


def flash(bank, folder, out):
    path = bank / (PANEL + ".gz")
    if (folder / "version").read_text() != version(path):
        raise ValueError("Wrong code or bank")
    _, tasks, *_ = read(path, PANEL)
    data = defaultdict(list)
    for job in jobs(len(tasks)):
        i, view, method = job
        with gzip.open(filename(folder, job), "rt") as f:
            r = json.load(f)
        if (
            job != (r["index"], r["view"], r["method"])
            or len(tasks[i].marks) != r["cases"]
        ):
            raise ValueError("Wrong run")
        for group in ("ALL", tasks[i].owner[0]):
            data[view, group, method].append(
                (*score(r), r["hits"], r["cases"], int(bool(r["error"])))
            )
    rows = []
    for (v, g, m), entries in data.items():
        a, s, p, h, n, e = zip(*entries, strict=True)
        rows.append(
            {
                "view": v,
                "group": g,
                "method": m,
                "episodes": len(entries),
                "Overall": fmean(a),
                "GSR": fmean(s),
                "PR": fmean(p),
                "micro_pr": sum(h) / sum(n),
                "successes": sum(s),
                "malformed": sum(e),
            }
        )
    for view in REPAIR:
        selected = [r for r in rows if r["group"] == "ALL" and r["view"] == view]
        if [r["method"] for r in selected] != C["controllers"]:
            raise ValueError("Incomplete methods")
        save(
            out / f"{view}_main.csv",
            [
                {
                    "Controller": r["method"],
                    **{"T1 " + k: r[k] for k in ("Overall", "GSR", "PR")},
                }
                for r in selected
            ],
        )
    save(out / "flash_scope.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--flash", type=Path)
    p.add_argument("--bank", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    offline(args.root, args.out)
    if args.flash:
        flash(args.bank, args.flash, args.out)
