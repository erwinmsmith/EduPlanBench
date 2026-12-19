"""Optimal contrast selection under a common independent planning prior."""

from itertools import permutations, product
from math import isclose, prod


def expected(p, order):
    # Continue only on the all-success and all-error branches.
    total = 1.0
    yes = no = 1.0
    for j in order[:-1]:
        yes *= p[j]
        no *= 1 - p[j]
        total += yes + no
    return total


def fixed(p):
    n = len(p)
    end = 1 << n
    cost = [0.0] * end
    choice = [0] * end
    yes = [1.0] * end
    no = [1.0] * end
    for m in range(1, end):
        a = m & -m
        j = a.bit_length() - 1
        yes[m] = yes[m ^ a] * p[j]
        no[m] = no[m ^ a] * (1 - p[j])
    for m in range(end - 2, -1, -1):
        left = (end - 1) ^ m
        low = float("inf")
        while left:
            a = left & -left
            left ^= a
            if cost[m | a] < low:
                low = cost[m | a]
                choice[m] = a
        cost[m] = low + (yes[m] + no[m] if m else 1)
    m = 0
    order = []
    while m != end - 1:
        a = choice[m]
        order.append(a.bit_length() - 1)
        m |= a
    assert isclose(cost[0], expected(p, order))
    return order, cost[0]


def adaptive(p):
    # Once the first label is seen, the only continuing outcomes repeat
    # it. A pairwise exchange shows that searching for its opposite is
    # optimal in descending probability of finding that opposite.
    n = len(p)

    def branch(order, i, success):
        remain = p[i] if success else 1 - p[i]
        value = 0.0
        for j in order:
            value += remain
            remain *= p[j] if success else 1 - p[j]
        return value

    plans = []
    for i in range(n):
        other = [j for j in range(n) if j != i]
        after_ok = sorted(other, key=lambda j: p[j])
        after_err = sorted(other, key=lambda j: -p[j])
        plans.append(
            (
                1 + branch(after_ok, i, True) + branch(after_err, i, False),
                i,
                after_err,
                after_ok,
            )
        )
    best, i, after_err, after_ok = min(plans)
    return ([i] + after_err, [i] + after_ok), best


class Lesson:
    def __init__(self, answers):
        self._truth = answers
        self.hits = {}

    def done(self):
        return len(self.hits) == len(self._truth) or len(set(self.hits.values())) == 2

    def ask(self, j):
        if self.done() or j in self.hits or not 0 <= j < len(self._truth):
            raise ValueError("Unavailable question")
        self.hits[j] = self._truth[j]
        return self.hits[j]

    def close(self):
        if not self.done():
            raise ValueError("Missing evidence")
        return (
            {0: "reteach", 1: "transfer"}.get(next(iter(self.hits.values())))
            if len(set(self.hits.values())) == 1
            else "contrast"
        )


def execute(y, plans):
    assert plans[0][0] == plans[1][0]
    lab = Lesson(y)
    first = lab.ask(plans[0][0])
    for j in plans[first][1:]:
        if lab.done():
            break
        lab.ask(j)
    assert set(lab.hits.values()) == set(y)
    return tuple(lab.hits), lab.close()


def tests():
    for p in (
        (0.1,),
        (0.3, 0.7),
        (0.1, 0.5, 0.9),
        (0.1, 0.8, 0.4, 0.6),
        (0.5, 0.5, 0.5),
    ):
        order, f = fixed(p)
        plan, a = adaptive(p)
        assert isclose(
            f, min(expected(p, list(o)) for o in permutations(range(len(p))))
        )

        def independent(pair):
            return sum(
                prod(v if b else 1 - v for v, b in zip(p, y)) * len(execute(y, pair)[0])
                for y in product((0, 1), repeat=len(p))
            )

        assert isclose(independent(plan), a) and isclose(independent((order, order)), f)
        assert a <= f + 1e-12
        if len(p) == 3 and p[0] != 0.5:
            assert a < f
    print("PASS: order enumeration, branch costs, early stopping")


if __name__ == "__main__":
    tests()
