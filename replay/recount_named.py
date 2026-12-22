"""Recount full-budget benchmark scores directly from saved experiment actions.

From replay/ run python recount_named.py main. The audit reads each trajectory
once and emits aggregate statistics only. It never initializes the model client.
"""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from teaching_pilot.named_policy import NAMES
from teaching_pilot.named_run import filename
from teaching_pilot.paper_tables import N


def runs(root, track, agent):
    """Require all course histories, classrooms and both practice streams."""
    for unit in range(1, N[track] + 1):
        for tape in range(2 if track == 3 else 1):
            path = filename(root, 4, track, agent, unit, tape)
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                entry = json.load(stream)
            run = entry["run"]
            identity = (
                entry["id"],
                entry["quarter"],
                entry["track"],
                run["mode"],
                run.get("tape", 0),
            )
            if identity != (unit, 4, track, agent, tape):
                raise ValueError(f"Unexpected run identity in {path}")
            yield run


def course(run, counts):
    closed = set()
    for step in run["log"]:
        for action in step["actions"]:
            stage = action["stage"]
            if stage not in ("check", "transfer"):
                raise ValueError("Unknown assessment stage")
            counts[stage] += 1
            if action["mark"]:
                counts[stage + "_pass"] += 1
                if stage == "transfer":
                    closed.add(action["error"])
        yield len(closed)
    counts["reached"] += bool(closed)


def tutorial(run, counts):
    valid = set()
    for step in run["log"]:
        valid.difference_update(step["withdrawn"])
        valid.update(step["delivered"])
        yield len(valid)
    if valid != {packet["pupil"] for packet in run["packets"]}:
        raise ValueError("Final handouts disagree with the delivery history")
    if len(run["scores"]) != run["size"]:
        raise ValueError("Missing tutoring scores")
    for score in run["scores"]:
        for metric in ("student", "independent", "mixed"):
            counts[metric] += score[metric]


def practice(run, counts):
    gain = 0.0
    pairs = set()
    for step in run["log"]:
        gain += step["increment"]
        counts["assignments"] += 1
        pair = frozenset(step["skills"])
        if len(pair) == 2:
            counts["joint"] += 1
            counts["bridge"] += any(len(pair & prior) == 1 for prior in pairs)
            pairs.add(pair)
        yield 100 * gain / run["size"]
    counts["positive"] += gain > 0


def recount(track, records):
    """Aggregate progress over the declared horizon, including early finishes."""
    progress = {1: course, 2: tutorial, 3: practice}[track]
    counts = Counter()
    area = end = 0.0
    units = eligible = 0
    for run in records:
        h = run["h"]
        if len(run["log"]) > h or (track != 2 and len(run["log"]) != h):
            raise ValueError("Unexpected trajectory length")
        if track == 3 and not run["size"]:
            if run["log"]:
                raise ValueError("Practice without a target")
            continue
        eligible += 1
        units += 1 if track == 3 else run["size"]
        curve = list(progress(run, counts))
        last = curve[-1] if curve else 0
        end += last
        area += (math.fsum(curve) + last * (h - len(curve))) / max(h, 1)

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    result = {"eligible": eligible, "units": units}
    if track == 3:
        result.update(
            AUG=ratio(area, units),
            Gain=ratio(end, units),
            Pos=ratio(counts["positive"], eligible),
            Joint=ratio(counts["joint"], counts["assignments"]),
            Bridge=ratio(counts["bridge"], counts["joint"]),
        )
    else:
        result.update(AUP=ratio(area, units), End=ratio(end, units))
        if track == 1:
            result.update(
                Any=ratio(counts["reached"], eligible),
                Check=ratio(counts["check_pass"], counts["check"]),
                Apply=ratio(counts["transfer_pass"], counts["transfer"]),
            )
        else:
            result.update(
                Own=ratio(counts["student"], units),
                AllMath=ratio(counts["independent"], units),
                Mixed=ratio(counts["mixed"], units),
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    report = {
        agent: {t: recount(t, runs(root, t, agent)) for t in N} for agent in NAMES
    }
    print(json.dumps(report, indent=2, allow_nan=False))
