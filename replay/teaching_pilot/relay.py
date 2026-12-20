"""A pre-assessment practice decision followed by a different combination."""

from itertools import product

import numpy as np

from .joint_kt import weights
from .pooled_skills import lattice


def relay(start, public, exams, tools, trans, h):
    """Plan under aggregate assessment tables. Grade the chosen policy on unseen items.
    At opening, both stage-specific public rubrics are known. To isolate the first
    choice, greedy and always-share also replan optimally after the first assessment.
    """
    plans = opening_plans(start, public, exams, tools, trans, h, preview=False)
    return {name: (int(k == 0), *values) for name, (k, *values) in plans.items()}


def opening_plans(start, public, exams, tools, trans, h, *, preview):
    """Return the opening skill index and the two gains followed by their item mean.
    Optional C practice informs the later test only. Drop each used item once.
    """
    if h < 1 or min(map(len, tools)) == 0 or len(tools[0]) + len(tools[2]) <= h:
        raise ValueError("Missing support for an opening or continuation")
    options = range(3 if preview else 2)
    a, b, c = start
    before = weights(a, b)
    later = weights(a, c)
    first, second = public
    ab, ac = exams
    count = (len(ab), len(ac))
    sealed = np.mean(ab, axis=0), np.mean(ac, axis=0)
    neutral = np.array([before @ sealed[0], later @ sealed[1]])
    target = np.column_stack((second, sealed[1]))

    def remainder(k):
        return tools[0][int(k == 0) :], tools[2][int(k == 2) :]

    def transition(k, signal):
        if k != 2:
            return (before * signal) @ trans[k], c
        # Slots for C use the high bit in (A,C). Its evidence is independent
        # of both skills tested at the first date.
        joint = (later * signal) @ trans[1]
        mass = joint.sum()
        if not mass:
            return np.zeros_like(before), c
        return before * mass, (joint[2] + joint[3]) / mass

    def continuation(k, diagnoses, mode="joint"):
        # Integrate the result of the first exercise and every joint assessment
        # given that exercise. Marginalize B only after the full assessment.
        value = np.zeros(2)
        mass = 0.0
        e = tools[k][0]
        remaining = remainder(k)
        for y in (1 - e, e):
            state, post_c = transition(k, y)
            for marks in product(*[(1 - p, p) for p in diagnoses]):
                v = state * np.prod(marks, axis=0)
                pr = v.sum()
                if pr:
                    belief = weights((v[1] + v[3]) / pr, post_c)
                    alpha, _ = lattice(belief, target, remaining, trans, mode, h)
                    value += pr * (belief @ alpha)
                    mass += pr
        if not np.isclose(mass, 1):
            raise ValueError("Lost branches")
        return value

    forecast = [transition(k, 1.0) for k in options]
    early = np.array([state @ first for state, _ in forecast])
    future = np.array([continuation(k, [first] * count[0])[0] for k in options])
    local = int(np.argmax(early))
    planned = int(np.argmax(early * count[0] + future * count[1]))
    actual = []
    for k in options:
        actual.append(np.array([forecast[k][0] @ sealed[0], continuation(k, ab)[1]]))
    result = {}
    actions = [
        ("shared", 0),
        ("partner", 1),
        ("next_only", local),
        ("both_goals", planned),
    ]
    if preview:
        actions.extend(
            [
                ("preview", 2),
                ("ab_only", int(np.argmax((early * count[0] + future * count[1])[:2]))),
            ]
        )
    for name, k in actions:
        gain = 100 * (actual[k] - neutral)
        result[name] = (k, *gain, np.average(gain, weights=count))

    # A schedule committed before either outcome uses the no-observation
    # forecast for both skills. It may optimize for both assessments.
    def unobserved(k, mode):
        state, post_c = forecast[k]
        belief = weights(state[1] + state[3], post_c)
        remaining = remainder(k)
        alpha, _ = lattice(belief, target, remaining, trans, mode, h)
        return belief @ alpha

    static = np.array([unobserved(k, "static") for k in options])
    locked = int(np.argmax(early * count[0] + static[:, 0] * count[1]))
    for name, k, future_score in (
        ("locked", locked, static[locked, 1]),
        ("ignore_first", planned, unobserved(planned, "joint")[1]),
        ("update_once", planned, continuation(planned, ab, "static")[1]),
    ):
        gain = 100 * (np.array([actual[k][0], future_score]) - neutral)
        result[name] = (k, *gain, np.average(gain, weights=count))
    return result


def observe_before(old, last, skills):
    """Restore the beginning of the last solo date. Only solo grades update this filter."""
    a, b, _c = skills
    date = max((last[k][0] for k in skills if k in last), default=None)
    if date is None or not any(k in last and last[k][0] == date for k in (a, b)):
        return None
    return tuple(
        last[k][1] if k in last and last[k][0] == date else old[k] for k in skills
    )
