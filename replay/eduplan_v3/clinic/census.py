"""Server-side paired audit over minimized private panels, no API."""

import argparse
import csv
import json
from pathlib import Path

from .audit import PANELS, POLICIES, run_audit
from .bank import read
from .core import REPAIR

DELAYS = ("defer", "stack", "selector")
CONTROLS = (*DELAYS, "once", "recent", "no_history")


def check(folder, panel):
    with (folder / "tasks.csv").open() as f:
        tasks = list(csv.DictReader(f))
    with (folder / "summary.csv").open() as f:
        summary = [r for r in csv.DictReader(f) if r["grouping"] == "cohort"]
    result = {}
    roster = None
    for view in REPAIR:
        sample = [r for r in tasks if r["condition"] == view]
        keys = {
            (r["student"], r["agenda"], r["cases"], r["errors"], r["history_errors"])
            for r in sample
        }
        if (
            not sample
            or len(keys) != len(sample)
            or any(r["hindsight"] != r["cases"] for r in sample)
            or (roster is not None and keys != roster)
        ):
            raise ValueError("Unpaired, duplicated or infeasible tasks")
        roster = keys
        rows = {(r["scope"], r["method"]): r for r in summary if r["condition"] == view}
        for group in ("ALL", *PANELS[panel]):
            part = [r for r in sample if group == "ALL" or r["cohort"] == group]
            for m in POLICIES:
                stats = rows[group, m]
                if len(part) != int(stats["tasks"]) or sum(
                    int(r[m + "_gsr"]) for r in part
                ) != int(stats["gsr_count"]):
                    raise ValueError("Summary mismatch")
        wins = [
            g
            for g in PANELS[panel]
            if all(float(rows[g, m]["gsr_gain"]) > 0 for m in DELAYS)
        ]
        result[view] = {
            "tasks": len(sample),
            "students": int(rows["ALL", "adaptive"]["students"]),
            "success": {m: int(rows["ALL", m]["gsr_count"]) for m in POLICIES},
            "groups_strict": wins,
            "consistent": len(wins) == len(PANELS[panel]),
            "min_selector_gap": int(float(rows["ALL", "selector"]["gsr_drop_one_min"])),
        }
    return result


def eligible(data):
    for v in ("bridge", "narrow"):
        scores = data[v]["success"]
        if data[v]["min_selector_gap"] <= 0 or any(
            scores["adaptive"] <= scores[m] for m in CONTROLS
        ):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--panels", nargs="+", choices=tuple(PANELS), default=list(PANELS)
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    results = {}
    for panel in args.panels:
        folder = args.out / panel
        print("starting", panel, flush=True)
        run_audit(
            read(args.bank / (panel + ".gz"), panel),
            folder,
            jobs=args.jobs,
            cache=args.out / "memo",
        )
        results[panel] = check(folder, panel)
        print(panel, json.dumps(results[panel]), flush=True)
    if "G" in results:
        print("G release criterion", eligible(results["G"]), flush=True)
    (args.out / "checked.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
