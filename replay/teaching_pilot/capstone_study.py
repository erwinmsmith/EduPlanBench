"""Pairwise transfer checks at course exit, with intermediate diagnostic feedback."""

import argparse
from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .capstone import Outcomes, construct, rebuild
from .course_kt import calendar, joint, update_axis
from .joint_kt import paired, prefix
from .preparation import calibration
from .shared_course import fixed_bound, simulate


def separate(c, audit):
    """A policy maximizing the two marginal pass probabilities with the same weights."""
    split = copy(c)
    split.gains = dict(c.gains)
    for k, (i, axis) in enumerate(c.skills):
        if (0, k) not in c.gains:
            continue
        u = c.units[i]
        public = audit[i]["public"][axis]
        reward = sum(axis in g.axes for g in c.goals if g.unit == i) * public
        row = np.stack(
            (update_axis(reward, axis, u.move, False) - reward, c.gains[0, k][1])
        )
        for t in range(len(c.days)):
            split.gains[t, k] = row
    return split


def learner(units, audit, reps, seed, prior):
    if not any(u.slots for u in units) or not any(
        y is None for u in units for v in u.visits for *_, y in v.tests
    ):
        return {}, {}
    c = construct(units)
    singles = separate(c, audit)
    out = Outcomes(c, audit)
    scale = 100 / len(c.goals)
    info = {
        "days": len(c.days),
        "after": sum(c.slots[d] for d in c.days if any(t < d for t in c.tests)),
        "start": sum(np.sum(c.units[g.unit].prior * g.sealed) for g in c.goals) * scale,
    }
    for j, name in enumerate(out.names):
        if out.counts[name]:
            info["start_" + name] = 100 * out.baseline[j] / out.counts[name]
    values = defaultdict(dict)
    for mode in (
        "fixed",
        "rolling",
        "without_pairs",
        "without_practice",
        "recent",
        "separate",
        "no_history",
    ):
        n = 1 if mode == "fixed" else reps
        metrics, rec = out.recorder(n)
        p = (
            [joint(prior[k] for k in u.skills) for u in units]
            if mode == "no_history"
            else None
        )
        policy = "rolling" if mode in ("separate", "no_history") else mode
        course = singles if mode == "separate" else c
        v, plan = simulate(course, n, seed, policy, record=rec, initial=p)
        values["exit"][mode] = np.broadcast_to(v * scale, (reps,))
        for j, name in enumerate(out.names):
            if out.counts[name]:
                values[name][mode] = np.broadcast_to(
                    metrics[:, j] * (100 / out.counts[name]), (reps,)
                )
        if mode == "fixed":
            default = plan[:, 0]
        elif mode == "rolling":
            rolling = plan
            info["different_fixed"] = np.mean(np.any(plan != default[:, None], axis=0))
        else:
            info["different_" + mode] = np.mean(np.any(plan != rolling, axis=0))
    upper = fixed_bound(c)
    if upper * scale + 1.0e-8 < values["exit"]["fixed"][0]:
        raise ArithmeticError("Invalid fixed upper bound")
    diff, _ = simulate(c, reps, seed, "review", default)
    values["exit"]["review_bound"] = values["exit"]["fixed"] + diff * scale
    values["exit"]["blind_bound"] = np.full(reps, upper * scale)
    return info, values


def study(cache, production, raw, fit, out, reps):
    if reps < 2:
        raise ValueError("Need repeated tapes")
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rates = {q: items["rate"][index[q]] for q in pairs}
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    details = []
    for sample, users in samples.items():
        for name in ("additive", "both"):
            grouped = defaultdict(lambda: defaultdict(list))
            for i, uid in enumerate(users):
                s = db[uid]
                used = {q for _, q, *_ in s}
                if len(used) != len(s):
                    raise ValueError("Expected unique first attempts")
                params = frozen[name]
                base = list(
                    calendar(s, items, model, index, pairs, pool, bank, solo, params)
                )
                prior, ability, _ = prefix(s, model, items)
                seed = int(sha("exit-transfer|" + uid)[:16], 16)
                for schedule in ("matched", "course"):
                    units, audit, counts = rebuild(
                        base,
                        used,
                        pool,
                        bank,
                        pairs,
                        rates,
                        ability,
                        params,
                        model,
                        index,
                        schedule,
                    )
                    info, values = learner(units, audit, reps, seed, prior)
                    row = dict(
                        sample=sample,
                        model=name,
                        schedule=schedule,
                        learner=i,
                        **counts,
                        **info,
                    )
                    for grade, policies in values.items():
                        for mode, x in policies.items():
                            grouped[schedule, grade][mode].append(x)
                            row[grade + "_" + mode] = x.mean()
                    details.append(row)
            for (schedule, grade), policies in grouped.items():
                full = np.asarray(policies["rolling"])
                for mode, val in policies.items():
                    if mode == "rolling":
                        continue
                    diff = full - np.asarray(val)
                    summary.append(
                        dict(
                            sample=sample,
                            model=name,
                            schedule=schedule,
                            grade=grade,
                            policy=mode,
                            learners=len(diff),
                            reps=reps,
                            rolling=full.mean(),
                            control=np.mean(val),
                            mc_se=diff.mean(axis=0).std(ddof=1) / np.sqrt(reps),
                            **paired(diff.mean(axis=1), 0.0),
                        )
                    )
            keys = dict.fromkeys((k for row in details for k in row), "")
            save(out / "T3_capstone_students.csv", [{**keys, **r} for r in details])
            save(out / "T3_capstone.csv", summary)
            print(sample, name, len(details), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", required=True, type=int)
    study(**vars(p.parse_args()))
