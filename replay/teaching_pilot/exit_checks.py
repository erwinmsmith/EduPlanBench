"""Build follow-up assignments from the original student's single-skill dates."""

from collections import defaultdict
from dataclasses import replace
from functools import cache

import numpy as np

from .course_kt import Visit, mask, update_axis
from .crossover import oriented
from .joint_kt import table


def last_tests(unit):
    events = {}
    for visit in unit.visits:
        for axes, *_ in visit.tests:
            if len(axes) != 2:
                raise ValueError("Expected the original paired assessments")
            events[tuple(sorted(axes))] = visit.date
    return events


def recorded_exit(unit, means):
    """Reserve every item in each eligible final tied batch for a passive check."""
    last = last_tests(unit)
    end = {
        k: max(t for ab, t in last.items() if k in ab)
        for k in {x for ab in last for x in ab}
    }
    leave = {}
    for visit in unit.visits:
        for k, *_ in visit.observed:
            if k in end and visit.date > end[k]:
                leave[k] = visit.date
    horizon = {**end, **leave}
    visits = []
    for v in unit.visits:
        exams = list(v.tests)
        observed = []
        choices = set(v.choices)
        for k, e, y in v.observed:
            if v.date == leave.get(k):
                bit = mask(len(unit.tools), k)
                exams.append(
                    (
                        (k,),
                        np.asarray(means[unit.skills[k]])[bit],
                        np.asarray(e)[bit],
                        y,
                    )
                )
                continue
            observed.append((k, e, y))
            if k in leave and v.date > end[k]:
                for pair, t in last.items():
                    if k in pair and t == end[k]:
                        choices.update(x for x in pair if horizon[x] > v.date)
        visits.append(
            Visit(v.date, tuple(exams), tuple(sorted(choices)), tuple(observed))
        )
    return replace(unit, visits=tuple(visits))


def alternate_exit(unit, used, bank, pairs, rates, ability, params):
    """One terminal parallel form per supported pair. No intermediate fake marks."""
    exams = []
    slots = defaultdict(set)
    for axes, last in sorted(last_tests(unit).items()):
        dates = [
            v.date
            for v in unit.visits
            if v.date > last and any(k in axes for k, *_ in v.observed)
        ]
        if not dates:
            continue
        key = tuple(unit.skills[k] for k in axes)
        candidates = [q for q in bank[tuple(sorted(key))] if q not in used]
        if not candidates:
            continue
        # The syllabus announces the random test pool. Integrate a uniform draw
        # after the last decision. No realization or future grade is exposed.
        avg = np.mean(
            [
                oriented(pairs[q], key, table(np.asarray(params), rates[q], ability))
                for q in candidates
            ],
            axis=0,
        )
        a, b = (mask(len(unit.tools), k) for k in axes)
        e = avg[a + 2 * b]
        exams.append((axes, e, e, None))
        for t in dates:
            slots[t].update(axes)
    if not exams:
        return unit
    visits = [
        replace(v, choices=tuple(sorted(set(v.choices) | slots[v.date])))
        for v in unit.visits
    ]
    visits.append(Visit(visits[-1].date + 1, tuple(exams), (), ()))
    return replace(unit, visits=tuple(visits))


def options(course):
    """Count a choice only at a reachable node with two completable actions."""
    earlier = {}
    first = {}
    for v in course.unit.visits:
        for axes, _, _, mark in v.tests:
            if len(axes) == 2 and mark is not None:
                for k in axes:
                    first.setdefault(k, v.date)
        if v.choices:
            earlier[v.date] = {k for k, t in first.items() if t < v.date}
    heard = set()
    actionable = set()

    @cache
    def possible(d):
        if sum(d) == course.h:
            return True
        eligible = {k for k, nxt in course.actions(d) if possible(nxt)}
        date = course.days[sum(d)][0]
        if eligible & earlier[date]:
            heard.add(date)
            if len(eligible) > 1:
                actionable.add(date)
        return bool(eligible)

    if not possible(course.initial):
        raise ValueError("Insufficient exercise bank")
    return heard, actionable


def real_exits(unit):
    """Predict original first attempts. Both filters see all prior solo marks.
    Compare final solos and real returns to the same pair after solo practice.
    """
    last_test = {}
    last_solo = {}
    beliefs = np.stack([unit.prior, unit.prior])
    bits = [mask(len(unit.tools), k) for k in range(len(unit.tools))]
    errors = defaultdict(list)
    for v in unit.visits:
        weights = np.ones_like(beliefs)
        for axes, _, e, y in v.tests:
            if y is None:
                raise ValueError("No logged outcome for a constructed form")
            if len(axes) == 1:
                errors["solo"].append((beliefs @ e - y) ** 2)
                weights[1] *= e if y else 1 - e
            else:
                key = tuple(sorted(axes))
                if key in last_test and any(
                    last_solo.get(k, -1) > last_test[key] for k in key
                ):
                    errors["joint"].append((beliefs @ e - y) ** 2)
            weights[0] *= e if y else 1 - e
        for axes, *_ in v.tests:
            if len(axes) == 2:
                last_test[tuple(sorted(axes))] = v.date
        for k, item, y in v.observed:
            last_solo[k] = v.date
            e = np.asarray(item)[bits[k]]
            weights *= e if y else 1 - e
        beliefs *= weights
        beliefs /= beliefs.sum(axis=1, keepdims=True)
        for k, _, _ in v.observed:
            beliefs = update_axis(beliefs, k, unit.move)
    return errors


def original_dates(unit, alternative):
    """Keep every parallel target but restore the original teaching opportunities."""
    old = {v.date: v.choices for v in unit.visits}
    return replace(
        alternative,
        visits=tuple(
            replace(v, choices=old.get(v.date, ())) for v in alternative.visits
        ),
    )
