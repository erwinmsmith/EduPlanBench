"""Keep the allocation of all non-transfer topics fixed and check real later responses."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .capstone import Outcomes, construct, rebuild
from .course_kt import calendar, mask, update_axis
from .exam_plan import comparison, control, syllabus
from .joint_kt import prefix
from .preparation import calibration
from .shared_course import dot, simulate


def later(unit):
    """One prediction per actual later integrated item. At a tie, predict
    every new response before releasing any mark or practice transition."""
    history = {}
    latest = {}
    p = np.stack([unit.prior] * 2)
    bits = [mask(len(unit.skills), k) for k in range(len(unit.skills))]
    for v in unit.visits:
        lik = np.ones_like(p)
        for (a, b), _, e, y in v.tests:
            if y is None:
                raise ValueError("Only recorded work can be validated")
            key = tuple(sorted((a, b)))
            if key in history:
                prev = history[key]
                practiced = sum(latest.get(k, -1) > prev for k in key)
                x, z = np.sum(bits[a] * p[0]), np.sum(bits[b] * p[0])
                independent = np.sum(
                    np.asarray([(1 - x) * (1 - z), x * (1 - z), (1 - x) * z, x * z])
                    * e[[0, 1 << a, 1 << b, (1 << a) + (1 << b)]]
                )
                forecast = np.r_[dot(p, e), independent]
                yield practiced, np.r_[(forecast - y) ** 2, y]
            lik[0] *= e if y else 1 - e
        for axes, *_ in v.tests:
            history[tuple(sorted(axes))] = v.date
        for k, item, y in v.observed:
            e = np.asarray(item)[bits[k]]
            lik *= e if y else 1 - e
            latest[k] = v.date
        p *= lik
        p /= p.sum(axis=1, keepdims=True)
        for k, _, _ in v.observed:
            p = update_axis(p, k, unit.move)


def protected(c, audit):
    """Flag every topic used by at least one pair lacking an alternate form."""
    locked = np.zeros(len(c.skills), dtype=bool)
    for g in c.goals:
        if g.axes not in audit[g.unit]["forecast"]:
            for k in g.axes:
                locked[c.offsets[g.unit] + k] = True
    return locked


def constrained(c, schedule, locked, policy, audit):
    """Fix a public timetable before the first grade. Never change an
    appointment involving a topic that can affect a fallback test."""
    priority = None
    if policy.startswith("protect_"):
        priority = comparison(c, audit, policy)
    else:
        planner = control(c, audit, policy)
        gains = {k: row[0] for (t, k), row in planner.gains.items() if not t}
    cursor = iter(schedule)

    def select(t, forecast, feasible):
        key = next(cursor)
        if locked[key]:
            return np.full(len(feasible), key)
        options = feasible & ~locked
        if not options.any(axis=1).all():
            raise ValueError("Exhausted transfer timetable")
        if priority is not None:
            return priority(t, forecast, options)
        value = np.full(options.shape, -np.inf)
        for k in np.flatnonzero(options.any(axis=0)):
            value[:, k] = dot(forecast[c.skills[k][0]], gains[k])
        value[~options] = -np.inf
        return value.argmax(axis=1)

    return select


def test_schedule(units, audit, reps, seed):
    if not any(u.slots for u in units) or not any(a["components"] for a in audit):
        return {}
    c = construct(units)
    locked = protected(c, audit)
    _, fixed = simulate(control(c, audit, "separate"), 1, seed, "fixed")
    agenda = fixed[:, 0]
    safe = locked[agenda]
    info = {"held": safe.sum(), "open": len(safe) - safe.sum()}
    out = Outcomes(
        c, audit, terminal=("components", "integrated", "matched", "fallback", "triple")
    )
    for policy in (
        "separate",
        "double",
        "focus_joint",
        "protect_transfer",
        "protect_static",
    ):
        metrics, record = out.recorder(reps)
        choose = constrained(c, agenda, locked, policy, audit)
        final, plan = simulate(c, reps, seed, "rolling", record=record, selector=choose)
        if not (plan[safe] == agenda[safe, None]).all() or locked[plan[~safe]].any():
            raise ArithmeticError("Changed an allocated exercise")
        if policy == "separate":
            ref = plan
        else:
            info["changed_" + policy] = np.mean(np.any(ref != plan, axis=0))
        info["exit_" + policy] = final.mean() * 100 / len(c.goals)
        for j, name in enumerate(out.names):
            if out.counts[name]:
                info[name + "_" + policy] = (
                    metrics[:, j].mean() * 100 / out.counts[name]
                )
    return info


def study(cache, production, raw, fit, out, reps, limit=None):
    if reps < 2:
        raise ValueError("Need repeated tapes")
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rates = {q: items["rate"][index[q]] for q in pairs}
    out.mkdir(exist_ok=True, parents=True)
    details = []
    logs = []
    for sample, users in samples.items():
        for name in ("additive", "both"):
            params = frozen[name]
            for i, uid in enumerate(users[:limit]):
                s = db[uid]
                used = {q for _, q, *_ in s}
                if len(used) != len(s):
                    raise ValueError("Requires first attempts")
                base = list(
                    calendar(s, items, model, index, pairs, pool, bank, solo, params)
                )
                checks = defaultdict(list)
                for u in base:
                    for count, scores in later(u):
                        checks["all"].append(scores)
                        checks[str(count)].append(scores)
                for category, values in sorted(checks.items()):
                    full, without, split, rate = np.mean(values, axis=0)
                    logs.append(
                        {
                            "sample": sample,
                            "model": name,
                            "learner": i,
                            "practice": category,
                            "items": len(values),
                            "full": full,
                            "without_pairs": without,
                            "independent": split,
                            "rate": rate,
                        }
                    )
                ability = prefix(s, model, items)[1]
                seed = int(sha("exit-transfer|" + uid)[:16], 16)
                original, audit, counts = rebuild(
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
                    "matched",
                )
                units, ledger = syllabus(
                    original, audit, used, bank, pairs, rates, ability, params
                )
                info = test_schedule(units, ledger, reps, seed)
                details.append(
                    dict(
                        sample=sample,
                        model=name,
                        learner=i,
                        reps=reps,
                        **counts,
                        **info,
                    )
                )
            keys = dict.fromkeys((k for row in details for k in row), "")
            save(out / "T3_allocation.csv", [{**keys, **row} for row in details])
            save(out / "T3_later.csv", logs)
            print(sample, name, len(details), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", required=True, type=int)
    p.add_argument("--limit", type=int)
    study(**vars(p.parse_args()))
