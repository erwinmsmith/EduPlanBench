"""End-of-course checks for both parts of each diagnosed skill combination."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from construct_audit.signals import sha

from .course_kt import Visit, mask, update_axis
from .crossover import oriented
from .exit_checks import alternate_exit, last_tests
from .joint_kt import table
from .shared_course import Syllabus


def split_items(pool, used):
    """Reserve one unseen solo item per skill by a locked item-only hash."""
    fresh = [q for q in pool if q not in used]
    if not fresh:
        return None, ()
    held = min(fresh, key=lambda q: sha("capstone-item|" + str(q)))
    return held, tuple(q for q in fresh if q != held)


def rebuild(
    base, used, pool, bank, pairs, rates, ability, params, model, index, schedule
):
    if schedule not in ("matched", "course"):
        raise ValueError(schedule)
    units = []
    audit = []
    coverage = defaultdict(int, combinations=0, supported=0, reassigned=0)
    for u in base:
        last = last_tests(u)
        coverage["combinations"] += len(last)
        held, practice = zip(
            *(split_items(pool[k], used) for k in u.skills), strict=True
        )
        active = [ab for ab in sorted(last) if all(held[k] is not None for k in ab)]
        coverage["supported"] += len(active)
        # Slots come from the timetable, independently of check availability.
        # Keep even a component with no scorable combination. Its appointments
        # can still be used by other units in the same learner's course.
        tools = tuple(tuple(model["E"][index[q]] for q in qs) for qs in practice)
        n = len(tools)
        bits = [mask(n, k) for k in range(n)]
        exams = []
        extra = defaultdict(list)
        skills = {k for ab in active for k in ab}
        public = {
            k: np.mean([model["E"][index[q]] for q in pool[u.skills[k]]], axis=0)[
                bits[k]
            ]
            for k in skills
        }
        sealed = {k: np.asarray(model["E"][index[held[k]]])[bits[k]] for k in skills}
        extra["public"] = public
        extra["alternate"] = {}
        for a, b in active:
            exams.append(((a, b), public[a] * public[b], sealed[a] * sealed[b], None))
            extra["mastery"].append((None, bits[a] * bits[b]))
            key = (u.skills[a], u.skills[b])
            new = [q for q in bank[tuple(sorted(key))] if q not in used]
            if new:
                avg = np.mean(
                    [
                        oriented(
                            pairs[q], key, table(np.asarray(params), rates[q], ability)
                        )
                        for q in new
                    ],
                    axis=0,
                )
                alternate = avg[bits[a] + 2 * bits[b]]
                extra["alternate"][a, b] = alternate
                extra["integrated"].append((None, alternate))
        for k in sorted(skills):
            extra["solo"].append((None, sealed[k]))
        for v in u.visits:
            for _, _, e, y in v.tests:
                if y is None:
                    raise ValueError("Expected a logged assessment schedule")
                extra["dated"].append((v.date, e))
        targets = {k for ab in last for k in ab}
        if schedule == "matched":
            old = alternate_exit(u, used, bank, pairs, rates, ability, params)
            scheduled = {v.date for v in old.visits if v.choices}
        else:
            scheduled = {
                v.date for v in u.visits if any(k in targets for k, _, _ in v.observed)
            }
        # There is one appointment per component and timestamp. Multiple
        # components on the same date form a simultaneous batch.
        if not active:
            coverage["reassigned"] += len(scheduled)
        visits = [
            replace(v, choices=tuple(sorted(targets)) if v.date in scheduled else ())
            for v in u.visits
        ]
        if exams:
            visits.append(Visit(visits[-1].date + 1, tuple(exams), (), ()))
        units.append(replace(u, tools=tools, visits=tuple(visits)))
        audit.append(extra)
    coverage["slots"] = sum(u.slots for u in units)
    coverage["units"] = len(units)
    for name in ("integrated", "dated", "solo", "mastery"):
        coverage[name + "_count"] = sum(len(a[name]) for a in audit)
    return units, audit, dict(coverage)


class Outcomes:
    """Read the same sampled actions on several endpoints without changing the plan."""

    def __init__(self, course, audit, *, terminal=("integrated", "solo", "mastery")):
        self.names = ("dated", *terminal)
        self.counts = {name: sum(len(a[name]) for a in audit) for name in self.names}
        self.gains = {}
        self.baseline = np.zeros(len(self.names))
        for i, (u, extra) in enumerate(zip(course.units, audit, strict=True)):
            if not np.isfinite(u.prior).all() or not np.isclose(u.prior.sum(), 1):
                raise ArithmeticError("Invalid starting belief")
            for j, name in enumerate(self.names):
                self.baseline[j] += sum(np.sum(u.prior * e) for _, e in extra[name])
        if not np.isfinite(self.baseline).all():
            raise ArithmeticError("Nonfinite exit expectation")
        for k, (i, axis) in enumerate(course.skills):
            u = course.units[i]
            if not course.inventory[k] or course.deadline[k] < 0:
                continue
            zero = np.zeros_like(u.prior)
            extra = audit[i]
            constant = [
                sum((e for _, e in extra[name]), zero) for name in self.names[1:]
            ]
            for day in course.days:
                dated = sum((e for date, e in extra["dated"] if date > day), zero)
                r = np.stack([dated, *constant])
                self.gains[day, k] = update_axis(r, axis, u.move, False) - r

    def recorder(self, n):
        values = np.zeros((n, len(self.names)))

        def record(day, k, loc, p):
            values[loc] += np.einsum("ij,kj->ik", p, self.gains[day, k])

        return values, record


def construct(units):
    return Syllabus(units, include_inactive=True, terminal_only=True)
