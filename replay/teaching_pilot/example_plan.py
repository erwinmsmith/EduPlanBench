"""Prepare a worked example for each immediately actionable correction, or decline."""

from collections import Counter
from math import prod

from .dispatch import inspect_steps


def allowed(stages, supplies, k):
    """After the check for k, which notes cover k without solving a later check?"""
    return {
        a
        for a, shown in enumerate(supplies)
        if k in shown and all(stages[j] <= stages[k] for j in shown)
    }


def reserve(stages, predictions, k):
    """Compare each candidate's success probability to the chance none is usable.

    Use a product approximation across steps and candidates. Keep all exact ties
    for uniform integration, with abstention winning an exact draw against a note.
    """
    probs = [
        row[k] * prod(1 - row[j] for j, stage in enumerate(stages) if stage > stages[k])
        for row in predictions
    ]
    if not probs or prod(1 - p for p in probs) >= max(probs):
        return set()
    return {a for a, p in enumerate(probs) if p == max(probs)}


def examples(case, gold, notes, truth, plan, supplies, predictions):
    actual = dict(inspect_steps(case, gold)[0])
    actions = dict(inspect_steps(case, notes)[0])
    score = Counter(
        tasks=len(actual),
        available=0,
        hits=0.0,
        early=0.0,
        valid_empty=0,
        issued=0,
        extras=0,
    )
    exact = float(actual == actions)
    for k in actual.keys() | actions.keys():
        choices = reserve(plan, predictions, k) if k in actions else set()
        score["issued"] += bool(choices)
        if k not in actual:
            score["extras"] += 1
            continue
        targets = allowed(truth, supplies, k)
        score["available"] += bool(targets)
        if choices:
            score["early"] += sum(
                any(truth[j] > truth[k] for j in supplies[a]) for a in choices
            ) / len(choices)
        if actions.get(k) != actual[k]:
            exact = 0.0
            continue
        if not choices:
            valid = float(not targets)
            score["valid_empty"] += valid
        else:
            valid = len(choices & targets) / len(choices)
            score["hits"] += valid
        exact *= valid
    score["exact"] = exact
    return score
