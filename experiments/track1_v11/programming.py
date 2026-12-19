"""First randomized feedback lab. No student code or feedback is executed."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from evaluate import arm_differences, by_arm, compare

ACTIONS = ("grading", "case", "prose")
FIELDS = [
    "student_id",
    "lab",
    "submission_timestamp",
    "exp_group",
    "consented",
    "age_18_plus",
    "test_name",
    "status",
    "ai_feedback_type",
    "ai_feedback_text",
]


def read(path):
    with ZipFile(path) as source:
        (member,) = [
            p
            for p in source.namelist()
            if p.endswith("/all_submissions_consolidated.csv")
        ]
        with source.open(member) as f:
            d = pd.read_csv(f, usecols=FIELDS, low_memory=False)
    d = d[
        d.consented.eq(True)
        & d.age_18_plus.eq(True)
        & d.lab.isin(
            ["lab02", "lab03", "lab05", "lab06", "lab07", "lab09", "lab10", "lab11"]
        )
    ].copy()
    d["delivered"] = d.pop("ai_feedback_text").fillna("").str.strip().ne("")
    d["time"] = pd.to_datetime(d.submission_timestamp, format="%Y-%m-%d-%H-%M-%S")
    if (
        d.duplicated(["student_id", "lab", "time", "test_name"]).any()
        or not d.status.isin(["passed", "failed"]).all()
    ):
        raise ValueError("Ambiguous grade")
    valid = d[d.exp_group.notna()]
    if (
        not valid.exp_group.map({0: "no_feedback", 1: "tc", 2: "nl"})
        .eq(valid.ai_feedback_type)
        .all()
    ):
        raise ValueError("Group disagrees with condition")
    return d.sort_values("time")


def retest(names, next_grades):
    """A missing grade is unresolved, never a verified success."""
    if not names:
        raise ValueError("No initial failures")
    passed = {k for k, v in next_grades.items() if v == "passed"}
    complete = names.issubset(next_grades)
    repaired = int(names.issubset(passed))
    return {
        "success": repaired,
        "upper": int(all(next_grades.get(k) != "failed" for k in names)),
        "partial": len(names & passed) / len(names),
        "complete": int(complete),
        "conditional": repaired if complete else np.nan,
    }


def earlier_success(events):
    for i, (_, attempt) in enumerate(events):
        tests = set(
            attempt.loc[attempt.delivered & attempt.status.eq("failed"), "test_name"]
        )
        if tests:
            if i + 1 == len(events):
                return False
            grades = events[i + 1][1].set_index("test_name").status.to_dict()
            return bool(retest(tests, grades)["success"])
    return False


def policy(history):
    latest = next((mode for mode, won in reversed(history) if won), 0)
    note = 0
    for mode, won in history:
        if won:
            note = mode
    return {"last": 2 if dict(history).get(2) else 0, "both": latest, "note": note}


def episodes(d):
    rows = []
    flow = {"enter": 0, "missing_group": 0, "clean_first": 0}
    next_tests = set(d.loc[d.lab == "lab06", "test_name"])
    for sid, student in d.groupby("student_id"):
        labs = {lab: list(g.groupby("time")) for lab, g in student.groupby("lab")}
        if "lab05" not in labs:
            continue
        flow["enter"] += 1
        target = labs["lab05"]
        start, first = target[0]
        if first.exp_group.isna().any():
            flow["missing_group"] += 1
            continue
        if student.loc[student.lab == "lab05", "exp_group"].nunique() != 1:
            raise ValueError("Unstable treatment")
        failures = first[first.status == "failed"]
        names = set(failures.test_name)
        if not names:
            flow["clean_first"] += 1
            continue
        history = []
        for mode, lab in enumerate(("lab02", "lab03"), 1):
            events = [(t, g) for t, g in labs.get(lab, []) if t < start]
            if any(not g.exp_group.eq(mode).all() for t, g in events):
                raise ValueError("Earlier lab condition changed")
            history.append((mode, earlier_success(events)))
        decisions = policy(history)
        grades = (
            target[1][1].set_index("test_name").status.to_dict()
            if len(target) > 1
            else {}
        )
        nxt = labs.get("lab06", [])
        observed = bool(nxt and nxt[0][0] > target[-1][0])
        complete = observed and set(nxt[0][1].test_name) == next_tests
        perfect = int(complete and nxt[0][1].status.eq("passed").all())
        rows.append(
            dict(
                period="lab05",
                cluster=sid,
                arm=int(first.exp_group.iloc[0]),
                delivered=int(failures.delivered.any()),
                returned=int(len(target) > 1),
                n_failed=len(names),
                n_tests=len(first),
                old=int(history[0][1]),
                recent=int(history[1][1]),
                next_seen=int(observed),
                next_complete=int(complete),
                next_success=perfect,
                next_conditional=perfect if complete else np.nan,
                **retest(names, grades),
                **decisions,
            )
        )
    return pd.DataFrame(rows), flow


def run(data):
    d, flow = episodes(data)
    if not d.both.equals(d.note):
        raise ValueError("Compressed note and full retrieval disagree")
    metrics = [
        "delivered",
        "returned",
        "complete",
        "success",
        "upper",
        "partial",
        "conditional",
        "next_seen",
        "next_complete",
        "next_success",
        "next_conditional",
        "n_failed",
        "n_tests",
        "old",
        "recent",
    ]
    comparisons = [
        ("case", "grading"),
        ("prose", "grading"),
        ("both", "last"),
        ("both", "mix"),
        ("both", "note"),
    ]
    comparisons += [("both", a) for a in ACTIONS]
    policies, deltas = compare(
        d, ACTIONS, ["last", "both", "note"], comparisons, "both"
    )
    switch = d[d.both != d["last"]]
    flow.update(
        eligible=len(d),
        switchers=len(switch),
        older_success=int(d.old.sum()),
        recent_success=int(d.recent.sum()),
    )
    return {
        "prog_flow": [flow],
        "prog_arms": by_arm(d, ACTIONS, metrics),
        "prog_effects": arm_differences(
            d, ACTIONS, ["success", "returned", "complete", "next_success", "partial"]
        ),
        "prog_switchers": by_arm(switch, ACTIONS, ["success", "complete", "delivered"]),
        "prog_policies": policies,
        "prog_deltas": deltas,
    }
