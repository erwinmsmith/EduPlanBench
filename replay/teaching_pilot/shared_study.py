"""Share fixed real lesson dates across pending assessments, without adding practice."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .course_kt import calendar
from .exit_checks import alternate_exit, recorded_exit
from .joint_kt import paired, prefix
from .preparation import calibration
from .shared_course import Syllabus, fixed_bound, simulate


def learner(units, reps, seed, *, include_inactive=False):
    active = [u for u in units if u.slots]
    row = {
        "active": len(active),
        "appointments": sum(u.slots for u in active),
        "exams": sum(u.questions for u in active),
    }
    if not active:
        return row, {}
    c = Syllabus(units, include_inactive=include_inactive)
    row["exams"] = len(c.goals)
    row["units"] = len(c.units)
    scale = 100 / len(c.goals)
    row["dates"] = len(c.days)
    row["cross_slots"] = sum(
        c.slots[day]
        for t, day in enumerate(c.days)
        if len({c.skills[k][0] for k in np.flatnonzero(c.live[t] & (c.inventory > 0))})
        > 1
    )
    row["after"] = sum(c.slots[d] for d in c.days if any(t < d for t in c.tests))
    fixed, path = simulate(c, 1, seed, "fixed")
    upper = fixed_bound(c)
    if upper + 1.0e-8 < fixed[0]:
        raise ArithmeticError("Invalid blind relaxation")
    improvement, _ = simulate(c, reps, seed, "review", path[:, 0])
    values = {
        "fixed": np.full(reps, fixed[0]),
        "blind_bound": np.full(reps, upper),
        "review_bound": fixed[0] + improvement,
    }
    schedules = {}
    for mode in ("rolling", "without_pairs", "without_practice", "recent", "returned"):
        values[mode], schedules[mode] = simulate(c, reps, seed, mode)
    for mode in ("fixed", "rolling", "without_pairs"):
        gain, plan = simulate(
            c, 1 if mode == "fixed" else reps, seed, mode, shared=False
        )
        values["local_" + mode] = np.broadcast_to(gain, (reps,))
        if mode == "rolling":
            local = plan
        elif mode == "without_pairs":
            row["local_without_pairs_different"] = np.mean(
                np.any(local != plan, axis=0)
            )
    for mode, seq in schedules.items():
        row[mode + "_different"] = np.mean(np.any(schedules["rolling"] != seq, axis=0))
    row["fixed_different"] = np.mean(np.any(schedules["rolling"] != path, axis=0))
    return row, {name: x * scale for name, x in values.items()}


def study(cache, production, raw, fit, out, reps):
    if reps < 2:
        raise ValueError("Insufficient tapes to estimate sampling variation")
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rates = {q: items["rate"][index[q]] for q in pairs}
    means = {
        k: np.mean([model["E"][index[q]] for q in qs], axis=0) for k, qs in pool.items()
    }
    details = []
    results = []
    out.mkdir(parents=True, exist_ok=True)
    for sample, users in samples.items():
        for name in ("additive", "both"):
            params = frozen[name]
            grouped = defaultdict(lambda: defaultdict(list))
            for i, uid in enumerate(users):
                rec = db[uid]
                base = list(
                    calendar(rec, items, model, index, pairs, pool, bank, solo, params)
                )
                ability = prefix(rec, model, items)[1]
                used = {q for _, q, *_ in rec}
                if len(used) != len(rec):
                    raise ValueError("Expected distinct first attempts")
                recorded = [recorded_exit(u, means) for u in base]
                parallel = [
                    alternate_exit(v, used, bank, pairs, rates, ability, params)
                    for v in base
                ]
                seed = int(sha("syllabus-tapes|" + uid)[:16], 16)
                for design, units in (
                    ("original", base),
                    ("all_pairs", base),
                    ("recorded", recorded),
                    ("alternate", parallel),
                ):
                    record, gains = learner(
                        units, reps, seed, include_inactive=design == "all_pairs"
                    )
                    for k, x in gains.items():
                        record[k] = x.mean()
                        grouped[design][k].append(x)
                    details.append(
                        dict(
                            sample=sample,
                            model=name,
                            learner=i,
                            design=design,
                            **record,
                        )
                    )
            for design, scores in grouped.items():
                v = {k: np.asarray(values) for k, values in scores.items()}
                v["shared_pair_effect"] = v["rolling"] - v["without_pairs"]
                v["local_pair_effect"] = v["local_rolling"] - v["local_without_pairs"]
                for ref in ("rolling", "returned", "shared_pair_effect"):
                    comparisons = (
                        ("local_pair_effect",)
                        if ref == "shared_pair_effect"
                        else scores
                    )
                    for mode in comparisons:
                        if ref == mode:
                            continue
                        delta = v[ref] - v[mode]
                        results.append(
                            dict(
                                sample=sample,
                                model=name,
                                design=design,
                                reference=ref,
                                policy=mode,
                                learners=len(delta),
                                reps=reps,
                                reference_mean=v[ref].mean(),
                                mean=v[mode].mean(),
                                mc_se=delta.mean(axis=0).std(ddof=1) / np.sqrt(reps),
                                **paired(delta.mean(axis=1), 0.0),
                            )
                        )
            keys = dict.fromkeys((k for r in details for k in r), "")
            save(out / "T3_shared_students.csv", [{**keys, **r} for r in details])
            save(out / "T3_shared.csv", results)
            print(sample, name, len(details), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", type=int, required=True)
    study(**vars(p.parse_args()))
