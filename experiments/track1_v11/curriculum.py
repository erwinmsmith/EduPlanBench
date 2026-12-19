"""Exploratory comparison of whole logged sequences, never synthetic continuations."""

import numpy as np
import pandas as pd

from evaluate import arm_differences, by_arm, compare
from programming import earlier_success, policy

PATHS = (
    "grading_case_prose_prose",
    "case_prose_grading_grading",
    "prose_grading_case_case",
)
ROTATIONS = {"lab05": 0, "lab06": 1, "lab07": 2, "lab09": 2}
FOLLOW = ("lab10", "lab11")


def followup(events, tests):
    grades = events[0][1] if events else None
    passed = 0 if grades is None else int(grades.status.eq("passed").sum())
    seen = 0 if grades is None else len(grades)
    score = passed / len(tests)
    return {
        "seen": int(seen > 0),
        "complete": int(seen == len(tests)),
        "success": score,
        "observed": seen / len(tests),
        "upper": score + 1 - seen / len(tests),
        "complete_case": score if seen == len(tests) else np.nan,
    }


def cohort(d):
    tests = {lab: set(d[d.lab == lab].test_name) for lab in FOLLOW}
    if d.loc[d.lab.isin(FOLLOW), "delivered"].any():
        raise ValueError("Follow-up contains AI messages")
    rows = []
    for sid, g in d.groupby("student_id"):
        labs = {lab: list(gg.groupby("time")) for lab, gg in g.groupby("lab")}
        if "lab05" not in labs:
            continue
        start, first = labs["lab05"][0]
        if first.exp_group.isna().any():
            continue
        arm = int(first.exp_group.iloc[0])
        history = [
            (mode, earlier_success([(t, v) for t, v in labs.get(lab, []) if t < start]))
            for mode, lab in enumerate(("lab02", "lab03"), 1)
        ]
        choices = policy(history)
        delivery = {}
        last = start
        for lab, offset in ROTATIONS.items():
            records = g[g.lab == lab]
            if not records.empty:
                if not records.exp_group.eq((arm + offset) % 3).all():
                    raise ValueError("Sequence inconsistent with initial group")
                last = max(last, records.time.max())
            delivery[lab + "_observed"] = int(not records.empty)
            delivery[lab + "_delivered"] = int(records.delivered.any())
        for lab in FOLLOW:
            events = labs.get(lab, [])
            rows.append(
                dict(
                    period=lab,
                    cluster=sid,
                    arm=arm,
                    overlap=int(bool(events and events[0][0] <= last)),
                    **choices,
                    **delivery,
                    **followup(events, tests[lab]),
                )
            )
    return pd.DataFrame(rows)


def run(data):
    panel = cohort(data)
    out = {}
    for lab, d in panel.groupby("period"):
        name = "sequence_" + lab + "_"
        measures = [
            "success",
            "observed",
            "upper",
            "complete_case",
            "seen",
            "complete",
            "overlap",
        ]
        metrics = measures + [key for key in d if key.startswith("lab")]
        out[name + "arms"] = by_arm(d, PATHS, metrics)
        out[name + "effects"] = arm_differences(
            d, PATHS, ["success", "observed", "complete"]
        )
        switch = d[d.both != d["last"]]
        out[name + "switchers"] = by_arm(switch, PATHS, measures)
        if switch.arm.eq(1).sum() > 1 and switch.arm.eq(0).sum() > 1:
            out[name + "older_effect"] = arm_differences(switch, PATHS, ["success"])[:1]
        comparisons = [("both", "last"), ("both", "note"), ("both", "mix")] + [
            ("both", f) for f in PATHS
        ]
        out[name + "policies"], out[name + "deltas"] = compare(
            d, PATHS, ["last", "both", "note"], comparisons, "both"
        )
    return out
