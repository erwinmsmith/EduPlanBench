"""Compare dated instruction with recorded or parallel exit checks."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .course_kt import Course, calendar, transfer, work
from .course_study import simulate
from .exit_checks import (
    alternate_exit,
    options,
    original_dates,
    real_exits,
    recorded_exit,
)
from .joint_kt import paired, prefix
from .preparation import calibration


def learner(units, redesigned, reps, seed, leaves, *, scheduled=None):
    row = Counter(
        units=len(units),
        active=0,
        slots=0,
        scored=0,
        earlier=0,
        related=0,
        choice=0,
        repeated=0,
        choice_slots=0,
        covered=0,
        exits=0,
        exits_in_active=0,
        paired_dates=0,
        logged_pair_dates=0,
    )
    scores = defaultdict(list)
    gaps = np.zeros((2, 2))
    for j, (u, lesson) in enumerate(zip(units, redesigned, strict=True)):
        row["exits"] += lesson.questions - u.questions
        if not lesson.slots:
            # With the same targets and fewer appointments, no practice gives
            # zero gain on every newly reached unit. Keep its tests in the denominator.
            if scheduled is not None and scheduled[j].slots:
                row["scored"] += lesson.questions
            continue
        c = Course(lesson)
        heard, choices = options(c)
        first = min(v.date for v in u.visits if v.tests)
        early = any(v.date > first and v.choices for v in lesson.visits)
        n_pairs = len(
            {
                v.date
                for v in lesson.visits
                if any(len(test[0]) == 2 for test in v.tests)
            }
        )
        row.update(
            active=1,
            slots=c.h,
            scored=lesson.questions,
            earlier=int(early),
            related=int(bool(heard)),
            choice=int(bool(choices)),
            repeated=int(len(choices) > 1),
            choice_slots=len(choices),
            exits_in_active=lesson.questions - u.questions,
            paired_dates=int(n_pairs >= 2),
            logged_pair_dates=int(sum(bool(v.tests) for v in u.visits) >= 2),
        )
        if work(c) <= leaves:
            row["covered"] += 1
            a, b = transfer(c)
            masked = transfer(c, hide_pairs=True)[0] if early else a
            gaps += np.stack((a - b, a - masked))
            if np.any(a[0] + 1e-10 < np.array([b[0], masked[0]])):
                raise ArithmeticError("Invalid policy ordering on public forms")
        values, _ = simulate(c, reps, [seed, j], compare_pairs=True)
        for mode, x in values.items():
            scores[mode].append(x)
    if not row["scored"]:
        return dict(row), {}
    if not row["active"]:
        for mode in (
            "locked",
            "once",
            "rolling",
            "recent",
            "no_tests",
            "past_only",
            "returned",
            "skip_pairs",
        ):
            scores[mode].append(np.zeros(reps))
    scale = 100 / row["scored"]
    for name, (public, sealed) in zip(("optional", "pairs"), gaps):
        row[name + "_public"] = scale * public
        row[name + "_hidden"] = scale * sealed
    return dict(row), {k: np.sum(v, axis=0) * scale for k, v in scores.items()}


def study(cache, production, raw, fit, out, reps, leaves):
    if reps < 2 or leaves < 0:
        raise ValueError("Invalid computational settings")
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rates = {q: items["rate"][index[q]] for q in pairs}
    means = {
        k: np.mean([model["E"][index[q]] for q in qs], axis=0) for k, qs in pool.items()
    }
    details = []
    results = []
    validation = []
    for sample, users in samples.items():
        for model_name in ("additive", "both"):
            params = frozen[model_name]
            grouped = defaultdict(lambda: defaultdict(list))
            for i, uid in enumerate(users):
                records = db[uid]
                used = {q for _, q, _, _ in records}
                if len(used) != len(records):
                    raise ValueError("Use the release of distinct first attempts")
                ability = prefix(records, model, items)[1]
                units = list(
                    calendar(
                        records, items, model, index, pairs, pool, bank, solo, params
                    )
                )
                recorded = [recorded_exit(u, means) for u in units]
                alternate = [
                    alternate_exit(u, used, bank, pairs, rates, ability, params)
                    for u in units
                ]
                common = {"sample": sample, "model": model_name, "learner": i}
                checks = [real_exits(lesson) for lesson in recorded]
                for target in ("solo", "joint"):
                    errors = [loss for check in checks for loss in check[target]]
                    if errors:
                        full, skip = np.mean(errors, axis=0)
                        validation.append(
                            dict(
                                **common,
                                target=target,
                                exits=len(errors),
                                full=full,
                                skip_pairs=skip,
                            )
                        )
                restricted = [
                    original_dates(u, a) for u, a in zip(units, alternate, strict=True)
                ]
                seed = int(sha("course-tapes|" + uid)[:16], 16)
                for design, lessons in [
                    ("original", units),
                    ("recorded", recorded),
                    ("alternate", alternate),
                    ("same_targets", restricted),
                ]:
                    row, values = learner(
                        units,
                        lessons,
                        reps,
                        seed,
                        leaves,
                        scheduled=alternate if design == "same_targets" else None,
                    )
                    for name, x in values.items():
                        row[name] = x.mean()
                        grouped[design][name].append(x)
                    details.append(dict(**common, design=design, **row))
            for design, policies in grouped.items():
                for name, values in policies.items():
                    a, b = np.asarray(policies["rolling"]), np.asarray(values)
                    results.append(
                        dict(
                            sample=sample,
                            model=model_name,
                            design=design,
                            policy=name,
                            learners=len(a),
                            reps=reps,
                            leaves=leaves,
                            average=b.mean(),
                            mc_se=(a - b).mean(axis=0).std(ddof=1) / np.sqrt(reps),
                            **paired(a.mean(axis=1), b.mean(axis=1)),
                        )
                    )
            print(sample, model_name, len(details), flush=True)
            out.mkdir(parents=True, exist_ok=True)
            keys = dict.fromkeys((k for row in details for k in row), "")
            save(out / "T3_exit_students.csv", [{**keys, **row} for row in details])
            save(out / "T3_exit_policies.csv", results)
            save(out / "T3_exit_prediction.csv", validation)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", type=int, required=True)
    p.add_argument("--leaves", type=int, required=True)
    study(**vars(p.parse_args()))
