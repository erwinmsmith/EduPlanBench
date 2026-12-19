"""Choose live contrasts using expected distinct follow-ups and public reference frequencies."""

from functools import lru_cache
from itertools import product
from math import fsum, prod


def recommend(calendar, options, current, rates):
    """Plan over evidenced needs only. Rebuild after the next real return.
    All simultaneous allocations are committed before seeing their joint outcomes.
    """
    if not any(k in options for k in current):
        return []
    groups = [
        tuple(k for k in batch if k in options)
        for batch in calendar
        if any(k in options for k in batch)
    ]
    assert set(groups[0]) <= set(current)
    routes = {k: {r.problem: r for r in reversed(rs)} for k, rs in options.items()}
    remaining = [frozenset() for _ in range(len(groups) + 1)]
    for w in reversed(range(len(groups))):
        remaining[w] = remaining[w + 1].union(*(routes[k].keys() for k in groups[w]))

    @lru_cache(None)
    def value(w, open_items):
        if not open_items:
            return 0.0, ()
        choices = groups[w]
        best = (-1.0, ())
        sets = [(*[i for i in routes[k] if i in open_items], None) for k in choices]
        for selected in product(*sets):
            assigned = tuple(
                (q, e) for q, e in zip(choices, selected, strict=True) if e is not None
            )
            issues = frozenset(e for q, e in assigned)
            if len(issues) < len(assigned):
                continue
            # If a slot and an eligible need are both unused, checking can only help.
            if any(
                e is None and open_items.intersection(routes[k]) - issues
                for k, e in zip(choices, selected, strict=True)
            ):
                continue
            terms = []
            for outcomes in product((0, 1), repeat=len(assigned)):
                marked = tuple(zip(assigned, outcomes, strict=True))
                probability = prod(rates[q, y] for (q, e), y in marked)
                if not probability:
                    continue
                done = {e for (q, e), y in marked if y}
                future = (open_items - done) & remaining[w + 1]
                terms.append(probability * (len(done) + value(w + 1, future)[0]))
            objective = fsum(terms)
            if objective > best[0]:
                best = objective, assigned
        return best

    return [routes[k][e] for k, e in value(0, remaining[0])[1]]
