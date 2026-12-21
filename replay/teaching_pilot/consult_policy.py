"""A single feedback policy across parallel classes, fitted and replayed in sample."""

from collections import defaultdict
from itertools import combinations

from .board_language import redact
from .workshop_math import expression
from .workshop_public import visible


def signals(topics, ids, scenarios, length):
    """Use only masked, newly submitted responses to the chosen review.

    Neither the attendance calendar, prior unopened work, section number, open
    requests nor the incoming replies are visible when choosing this review.
    An empty request is a wait under the normal public interface.
    """
    data = {}
    for j in ids:
        for i, c in enumerate(topics[j].cases):
            for t, (_, text) in enumerate(c.record.turns[:-1], 1):
                for w in visible(text):
                    op = expression(w["calculation"])[0]
                    data.setdefault((j, i, t, op), []).append(
                        (j, w["id"], redact(w["sentence"]))
                    )
    return [
        [
            {
                op: tuple(
                    x
                    for j, i in zip(ids, roster, strict=True)
                    for x in data.get((j, i, t, op), ())
                )
                for op in "+-*/"
            }
            for t in range(1, length + 1)
        ]
        for roster, _ in scenarios
    ]


def identity(x):
    """Public action represented by question, submission, and curriculum objective."""
    return x.lesson, x.turn, x.index, x.target, x.method


def bind(model, events, marks, signals):
    """Nonanticipativity includes the recipients, citations and two-line exercises."""
    choices = defaultdict(dict)
    for (j, t, a), v in events.items():
        choices[j, t][a] = v
    for (j, t, x), v in marks.items():
        choices[j, t]["issue", identity(x)] = v
    for j, k in combinations(range(len(signals)), 2):
        split = None
        for t, (left, right) in enumerate(zip(signals[j], signals[k], strict=True), 1):
            a, b = choices[j, t], choices[k, t]
            for key in a.keys() | b.keys():
                constraint = model.add(a.get(key, 0) == b.get(key, 0))
                if split is not None:
                    constraint.only_enforce_if(split.Not())
            reveal = [a["review", op] for op in left if left[op] != right[op]]
            if reveal:
                past = [] if split is None else [split]
                split = model.new_bool_var("")
                model.add_max_equality(split, past + reveal)


def policy(signals, certificate):
    """Build a lookup tree and reject any decision depending on unseen information."""
    from .consult_bounds import Link, freeze

    table = {}
    outcomes = defaultdict(set)
    for path, rows in zip(certificate["paths"], signals, strict=True):
        by_time = {e["turn"]: e for e in path}
        history = ()
        for t, row in enumerate(rows, 1):
            e = by_time.get(t, {"action": ("wait",), "items": []})
            action = freeze(e["action"])
            people = tuple(
                sorted(
                    identity(Link(**{**r, "method": freeze(r["method"])}))
                    for r in e["items"]
                )
            )
            decision = (action, people)
            if table.setdefault(history, decision) != decision:
                raise ValueError("A decision used an unrevealed difference")
            reply = row[action[1]] if action[0] == "review" else ()
            outcomes[history].add(reply)
            history = history + (reply,)
    return table, sum(len(v) > 1 for v in outcomes.values())


def replay(table, length, observe):
    """Execute a fitted plan without a scenario identifier or a future-response array."""
    history = ()
    for t in range(1, length + 1):
        if history not in table:
            raise ValueError("Unseen feedback history")
        action, people = table[history]
        yield t, action, people
        response = observe(t, action[1]) if action[0] == "review" else ()
        history += (response,)
