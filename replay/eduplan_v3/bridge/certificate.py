"""Can a student-local lookup table always support a shortest group lesson?

Even allow the instructor to order the class resources optimally afterwards.
Only the choice of pair per individual information state is frozen across dates.
"""

from functools import cache
from itertools import product

from .core import shortest


def possible_pairs(n, need):
    a, b = need
    return frozenset(
        (i, j) for i in range(n) if a & (1 << i) for j in range(n) if b & (1 << j)
    )


@cache
def alternatives(n, requests):
    length = len(shortest(n, requests))
    allowed = [possible_pairs(n, x) for x in requests]
    result = set()
    for order in product(range(n), repeat=length):
        earlier = frozenset(
            (order[i], order[j]) for i in range(length) for j in range(i + 1, length)
        )
        choices = tuple(s & earlier for s in allowed)
        if all(choices):
            result.add(choices)
    return tuple(result)


def local_possible(n, demands):
    sets = sorted({tuple(sorted(set(req))) for req in demands if req})
    if len(sets) < 2:
        return True
    keys = sorted({x for s in sets for x in s})
    constraints = []
    for req in sets:
        if len(req) == 1:
            continue
        domains = alternatives(n, req)
        constraints.append((tuple(keys.index(p) for p in req), domains))
    constraints.sort(key=lambda p: len(p[1]))

    @cache
    def feasible(i, choices):
        if i == len(constraints):
            return True
        indices, domains = constraints[i]
        for domain in domains:
            next_choices = list(choices)
            for j, solutions in zip(indices, domain, strict=True):
                next_choices[j] = choices[j] & solutions
                if not next_choices[j]:
                    break
            else:
                if feasible(i + 1, tuple(next_choices)):
                    return True
        return False

    return feasible(0, tuple(possible_pairs(n, x) for x in keys))


class Partners:
    """Enumerate every contemporaneous peer pairing in one chapter workshop."""

    def __init__(self, n):
        self.n = n
        self.seen = set()
        self.common = 0
        self.by_person = {}
        self.unusable = 0

    def observe(self, date, requests):
        from itertools import combinations

        for left, right in combinations(sorted(requests), 2):
            a, b = requests[left], requests[right]
            key = (left, right, a, b)
            if key in self.seen:
                continue
            self.seen.add(key)
            shared = possible_pairs(self.n, a) & possible_pairs(self.n, b)
            if not shared:
                continue
            self.common += 1
            for who, state, peer in ((left, a, right), (right, b, left)):
                self.by_person.setdefault((who, state), []).append((date, peer, shared))

    def results(self):
        from itertools import combinations

        conflict = 0
        later = 0
        witness = None
        for rows in self.by_person.values():
            different = [
                (d, e, x, y)
                for (d, p, x), (e, q, y) in combinations(rows, 2)
                if p != q and not x & y
            ]
            if different:
                conflict += 1
                later += int(any(d < e for d, e, x, y in different))
                if witness is None:
                    witness = different[0]
        return {
            "peer_pairs": len(self.seen),
            "shared_possible": self.common,
            "changed_partner_conflicts": conflict,
            "across_dates": later,
            "peer_conflict_workshops": int(conflict > 0),
        }, witness
