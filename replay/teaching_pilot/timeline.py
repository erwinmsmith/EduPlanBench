"""Evaluate the whole preparation calendar against a single optimized review."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save

from .joint_kt import paired
from .preparation import calibration, instruments, sequence
from .review_schedule import solve


def summary(rows, samples, max_length, outside):
    coverage, stats = [], []
    for sample, users in samples.items():
        matching = [x for x in rows if x[0] == sample]
        for panel, selected in (
            ("all", matching),
            ("solo", [x for x in matching if x[2].source != "mixed"]),
            ("mixed", [x for x in matching if x[2].source == "mixed"]),
            ("more_preparation", [x for x in matching if x[2].pre_slots > 1]),
        ):
            if not selected:
                continue
            groups = defaultdict(list)
            for _, uid, lesson, scores in selected:
                groups[uid].append(scores)
            lengths = [x[2].pre_slots + x[2].duration for x in selected]
            coverage.append(
                {
                    "sample": sample,
                    "panel": panel,
                    "roster": len(users),
                    "learners": len(groups),
                    "windows": len(selected),
                    "slots": sum(lengths),
                    "exercises": sum(sum(x[2].sizes) for x in selected),
                    "bundled": sum(max(x[2].sizes) > 1 for x in selected),
                    "multi": sum(n > 2 for n in lengths),
                    "both": sum(
                        x[2].duration > 1 and x[2].pre_slots > 1 for x in selected
                    ),
                    "largest": max_length,
                    "outside": outside[sample, panel],
                }
            )
            if len(groups) < 2:
                continue
            for (model, calendar), plans in selected[0][-1].items():

                def average(policy, field, key=(model, calendar), groups=groups):
                    return np.array(
                        [
                            np.mean([s[key][policy][field] for s in one])
                            for one in groups.values()
                        ]
                    )

                full = average("adaptive", "total")
                for policy in plans:
                    vals = average(policy, "total")
                    decisions = [
                        (r[2], r[3][model, calendar][policy]) for r in selected
                    ]
                    stats.append(
                        dict(
                            sample=sample,
                            panel=panel,
                            model=model,
                            calendar=calendar,
                            policy=policy,
                            learners=len(groups),
                            windows=len(selected),
                            early=average(policy, "early").mean(),
                            late=average(policy, "late").mean(),
                            total=vals.mean(),
                            public_gap=average(policy, "public_gap").mean(),
                            feedback=average(policy, "feedback").mean(),
                            repeat=average(policy, "repeat").mean(),
                            any_switch=sum(
                                v["responsive_dates"] > 0 for l, v in decisions
                            ),
                            repeated_switch=sum(
                                v["responsive_dates"] > 1 for l, v in decisions
                            ),
                            review_before=sum(
                                0
                                < v["review"]
                                < (l.pre_slots if calendar != "last" else 1)
                                for l, v in decisions
                            ),
                            review_after=sum(
                                v["review"] > (l.pre_slots if calendar != "last" else 1)
                                for l, v in decisions
                            ),
                            **paired(full, vals),
                        )
                    )
    return coverage, stats


def study(cache, production, raw, fit, out):
    db, tags, items, m, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rows = []
    outside = Counter()
    max_length = 0
    for sample, users in samples.items():
        for uid in users:
            records = db[uid]
            used = {q for _, q, _, _ in records}
            for lesson in sequence(records, items, m, tags, index, pairs, solo):
                length = lesson.pre_slots + lesson.duration
                if sample == "roster":
                    max_length = max(max_length, length)
                elif length > max_length:
                    # Development check only over lengths supported on the entire roster.
                    outside[sample, "all"] += 1
                    outside[
                        sample, "mixed" if lesson.source == "mixed" else "solo"
                    ] += 1
                    if lesson.pre_slots > 1:
                        outside[sample, "more_preparation"] += 1
                    continue
                tools = tuple(
                    [m["E"][index[q]] for q in pool[k] if q not in used][
                        : sum(lesson.sizes)
                    ]
                    for k in lesson.abc
                )
                scores = {}
                for model in ("additive", "both"):
                    public, sealed = instruments(
                        lesson, model, items, index, pairs, bank, frozen
                    )
                    for calendar, start, n in (
                        ("whole", lesson.first_start, lesson.pre_slots),
                        ("last", lesson.start, 1),
                        ("packet", lesson.first_start, lesson.pre_slots),
                    ):
                        if (lesson.pre_slots == 1 and calendar == "last") or (
                            calendar == "packet" and max(lesson.sizes) == 1
                        ):
                            scores[model, calendar] = scores[model, "whole"]
                        else:
                            scores[model, calendar] = solve(
                                start,
                                public,
                                sealed,
                                tools,
                                m["T"][0],
                                n,
                                lesson.duration,
                                sizes=lesson.sizes if calendar == "packet" else None,
                            )
                rows.append((sample, uid, lesson, scores))
        print(
            sample,
            len(users),
            sum(x[0] == sample for x in rows),
            outside[sample, "all"],
            flush=True,
        )
    coverage, stats = summary(rows, samples, max_length, outside)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T3_calendar.csv", coverage)
    save(out / "T3_review.csv", stats)
    detail = []
    # Local group numbers let a reader recompute the paired summaries
    # without the student identifiers or the private matching table.
    learners = {}
    for n, (sample, uid, lesson, scores) in enumerate(rows):
        learner = learners.setdefault((sample, uid), len(learners))
        for (model, calendar), plans in scores.items():
            before = lesson.pre_slots if calendar != "last" else 1
            for policy, values in plans.items():
                detail.append(
                    dict(
                        sample=sample,
                        learner=learner,
                        window=n,
                        source=lesson.source,
                        model=model,
                        calendar=calendar,
                        before=before,
                        after=lesson.duration,
                        exercises=sum(lesson.sizes)
                        if calendar == "packet"
                        else before + lesson.duration,
                        policy=policy,
                        **values,
                    )
                )
    save(out / "T3_decisions.csv", detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(key, type=Path)
    study(**vars(p.parse_args()))
