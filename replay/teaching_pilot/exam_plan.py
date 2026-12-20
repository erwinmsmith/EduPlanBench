"""Plan against the announced assessment format for each skill pair."""

from copy import copy
from dataclasses import replace

import numpy as np

from .course_kt import mask, update_axis
from .crossover import oriented
from .joint_kt import table


def syllabus(units, audit, used, bank, pairs, rates, ability, params):
    """For pairs with an alternate problem, add the new joint assessment.
    Keep a separate record for the same pairs under both formats.
    Use the original two checks where there is no alternate joint assessment.
    """
    result = []
    ledger = []
    for u, info in zip(units, audit, strict=True):
        new = dict(info)
        new.update(matched=[], fallback=[], triple=[], components=[], forecast={})
        visits = []
        for v in u.visits:
            tests = []
            for axes, public, sealed, y in v.tests:
                if y is not None:
                    tests.append((axes, public, sealed, y))
                    continue
                a, b = axes
                new["components"].append((None, sealed))
                key = (u.skills[a], u.skills[b])
                catalog = bank[tuple(sorted(key))]
                familiar = [q for q in catalog if q in used]
                if not familiar:
                    raise ValueError("No diagnostic for this pair")
                if len(familiar) == len(catalog):
                    new["fallback"].append((None, sealed))
                    tests.append((axes, public, sealed, None))
                    continue
                # No exit item identity, item parameter or learner mark enters
                # this forecast. Use training profiles of the scheduled forms.
                bit = mask(len(u.skills), a) + 2 * mask(len(u.skills), b)
                estimate = np.mean(
                    [
                        oriented(
                            pairs[q], key, table(np.asarray(params), rates[q], ability)
                        )
                        for q in familiar
                    ],
                    axis=0,
                )[bit]
                new["matched"].append((None, sealed))
                final = info["alternate"][axes]
                new["forecast"][axes] = estimate
                new["triple"].append((None, sealed * final))
                tests.append((axes, public * estimate, sealed * final, None))
            visits.append(replace(v, tests=tuple(tests)))
        if set(new["forecast"]) != set(info["alternate"]):
            raise ValueError("Unmatched exam")
        result.append(replace(u, visits=tuple(visits)))
        ledger.append(new)
    return result, ledger


def independent(c):
    """Keep each skill's own posterior. Average its partner over the
    entry distribution instead of tracking the pair during planning."""
    other = copy(c)
    other.gains = {}
    for k, (i, axis) in enumerate(c.skills):
        if (0, k) not in c.gains:
            continue
        u = c.units[i]
        bits = mask(len(u.tools), axis)
        reward = sum(g.public for g in c.goals if g.unit == i and axis in g.axes)
        avg = np.array(
            [
                np.sum(u.prior * reward[indices])
                for indices in (
                    np.arange(len(bits)) - (bits << axis),
                    np.arange(len(bits)) + ((1 - bits) << axis),
                )
            ]
        )
        value = avg[bits]
        row = np.stack(
            (update_axis(value, axis, u.move, False) - value, c.gains[0, k][1])
        )
        for t in range(len(c.days)):
            other.gains[t, k] = row
    return other


def control(course, audit, objective):
    """Change public priorities only, preserving the exam, timetable and grader.

    'switch' replaces two single checks by one integrated item if available.
    'focus_*' asks whether a separate transfer-only course would generalize.
    All other courses retain every original goal.
    """
    if objective not in (
        "separate",
        "double",
        "switch",
        "sum",
        "focus_joint",
        "focus_double",
        "focus_separate",
        "fallback",
    ):
        raise ValueError(objective)
    other = copy(course)
    other.gains = {}
    for k, (i, axis) in enumerate(course.skills):
        if (0, k) not in course.gains:
            continue
        u = course.units[i]
        info = audit[i]
        forecast = info["forecast"]
        reward = np.zeros_like(u.prior)
        for g in course.goals:
            if g.unit != i or axis not in g.axes:
                continue
            a, b = g.axes
            single = info["public"][axis]
            double = info["public"][a] * info["public"][b]
            test = forecast.get(g.axes)
            if objective.startswith("focus_") and test is None:
                continue
            if objective == "fallback":
                if test is None:
                    reward += double
            elif objective in ("separate", "focus_separate"):
                reward += single
            elif objective in ("double", "focus_double"):
                reward += double
            elif objective == "sum":
                reward += single if test is None else single + test
            else:
                reward += double if test is None else test
        row = np.stack(
            (update_axis(reward, axis, u.move, False) - reward, course.gains[0, k][1])
        )
        for t in range(len(course.days)):
            other.gains[t, k] = row
    return other


def select(values, feasible, policy):
    separate, double, joint, *groups = values
    ref = separate.argmax(axis=1)
    rows = np.arange(len(ref))
    allowed = feasible.copy()
    for score in (double, joint, *groups):
        allowed &= score >= score[rows, ref, None]
    first, second = (
        (joint, double) if policy == "protect_components" else (double, joint)
    )
    for score in (first, second, separate):
        best = np.where(allowed, score, -np.inf).max(axis=1, keepdims=True)
        allowed &= score == best
    return allowed.argmax(axis=1)


def comparison(c, audit, policy):
    """Compare against the marginal suggestion at today's belief.
    No prediction constraint is a guarantee about an entire future trajectory."""
    if policy not in (
        "protect_transfer",
        "protect_components",
        "protect_groups",
        "protect_static",
    ):
        raise ValueError(policy)
    targets = ["separate", "double", "focus_joint"]
    if policy in ("protect_groups", "protect_static"):
        targets.extend(["focus_double", "fallback"])
    planners = [control(c, audit, x) for x in targets]
    public = {}
    units = [i for i, k in c.skills]
    for k, (i, axis) in enumerate(c.skills):
        if (0, k) not in c.gains:
            continue
        row = np.stack([x.gains[0, k][0] for x in planners])
        if policy == "protect_static":
            # Keep exactly the same reference. Only current partner information
            # is removed from the estimated marginal effect of practising k.
            u = c.units[i]
            base = np.arange(len(u.prior)) - (c.bits[k] << axis)
            frozen = np.stack(
                [
                    np.einsum("ij,j->i", row[1:, base + (bit << axis)], u.prior)
                    for bit in (0, 1)
                ],
                axis=1,
            )
            row[1:] = frozen[:, c.bits[k]]
        public[k] = row

    def choose(t, forecast, feasible):
        values = np.full((len(targets), *feasible.shape), -np.inf)
        for k in np.flatnonzero(feasible.any(axis=0)):
            values[:, :, k] = np.einsum("ik,jk->ji", forecast[units[k]], public[k])
        values[:, ~feasible] = -np.inf
        return select(values, feasible, policy)

    return choose
