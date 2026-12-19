"""Optimal full-chain orders under the same fitted distribution. No rollouts."""

from collections import Counter
from functools import lru_cache
from itertools import permutations


def edge(a, b):
    return int(a is not None and a != b)


def contrasts(start, sequence):
    value = 0
    for y in sequence:
        value += edge(start, y)
        start = y
    return value


def ceiling(start, ys):
    """If the teacher already knew every mark, alternate as long as possible."""
    counts = Counter(ys)
    if start is None:
        return min(2 * min(counts[0], counts[1]), max(0, len(ys) - 1))
    return 2 * min(counts[0], counts[1]) + int(counts[1 - start] > counts[start])


def best(options):
    """Prefer the smallest case position on exact ties."""
    return max(options, key=lambda pair: pair[0])


class Model:
    """One row per prior learner, no target learner outcomes. Costs are exact integers."""

    def __init__(self, n, rows):
        if n < 1 or any(len(r) != n or not set(r) <= {0, 1} for r in rows):
            raise ValueError("Expected binary questions on the same menu")
        self.n = n
        self.ids = tuple(range(n))
        self.rows = tuple(rows)
        self.support = tuple(sorted(Counter(self.rows).items()))
        self.total = len(rows)
        self.ones = tuple(sum(y[j] for y in rows) for j in self.ids)

        @lru_cache(None)
        def fixed(last, left, joint):
            if not left:
                return 0, ()

            def branch(i):
                score, order = fixed(i, tuple(j for j in left if j != i), joint)
                if last is None:
                    add = 0
                elif last < 0:
                    add = sum(edge(-last - 1, r[i]) for r in self.rows) * self.total
                elif joint:
                    add = sum(edge(r[last], r[i]) for r in self.rows) * self.total
                else:
                    a, b = self.ones[last], self.ones[i]
                    add = a * (self.total - b) + b * (self.total - a)
                return score + add, (i, *order)

            return best(branch(i) for i in left)

        @lru_cache(None)
        def marginal(last, left):
            if not left:
                return 0, None
            return best(
                (expected(i, last, tuple(j for j in left if j != i)), i) for i in left
            )

        def expected(i, last, rest):
            return sum(
                c * (edge(last, y) * self.total ** len(rest) + marginal(y, rest)[0])
                for y, c in enumerate((self.total - self.ones[i], self.ones[i]))
            )

        @lru_cache(None)
        def empirical(last, left, pool):
            if not left:
                return 0, None
            if not pool:
                return 0, left[0]
            return best(
                (conditional(i, last, tuple(j for j in left if j != i), pool), i)
                for i in left
            )

        def conditional(i, last, rest, pool):
            score = 0
            for y in (0, 1):
                after = tuple((r, c) for r, c in pool if r[i] == y)
                score += (
                    edge(last, y) * sum(c for r, c in after)
                    + empirical(y, rest, after)[0]
                )
            return score

        self.fixed = fixed
        self.marginal = marginal
        self.empirical = empirical
        self.conditional = conditional

    def order(self, start, joint=False):
        return self.fixed(None if start is None else -1 - start, self.ids, joint)

    def root_costs(self, start):
        return tuple(
            self.conditional(i, start, self.ids[:i] + self.ids[i + 1 :], self.support)
            for i in self.ids
        )

    def certificate(self, start):
        """Reference totals, not claims about new learners."""
        if not self.total:
            return 0, 0, ()
        roots = self.root_costs(start)
        f = self.order(start, True)[0] // self.total
        d = self.empirical(start, self.ids, self.support)[0]
        if not f <= d == max(roots):
            raise RuntimeError("Invalid reference optimum")
        return f, d, tuple(i for i, v in enumerate(roots) if v == d)

    def choose(self, method, start, opened):
        """The only live input is the ordered transcript so far."""
        used = {i for i, y in opened}
        left = tuple(i for i in self.ids if i not in used)
        last = opened[-1][1] if opened else start
        if not self.total or method == "syllabus":
            return left[0]
        if method in ("fixed", "fixed_joint"):
            return self.order(start, method == "fixed_joint")[1][len(opened)]
        if method == "adaptive":
            return self.marginal(last, left)[1]
        if method == "greedy":
            if last is None:
                return self.marginal(last, left)[1]
            return max(left, key=lambda i: self.ones[i] if not last else -self.ones[i])
        if method == "joint":
            pool = tuple(
                (row, c)
                for row, c in self.support
                if all(row[i] == y for i, y in opened)
            )
            return self.empirical(last, left, pool)[1]
        if method == "rescan":
            target = self.marginal(last, left)[1]
            return next(i for i in self.ids if i == target)
        raise ValueError(method)


class Defer:
    """Optimize the priority AND contingent deferrals. Visit all deferred items FIFO.

    Unlike deletion this can change the actual order. A single extra pass
    is a sensitivity control. The primary teacher has no pass budget.
    """

    def __init__(self, model):
        self.model = model
        n = model.total

        def process(i, last, left, queue):
            return sum(
                c
                * (
                    edge(last, y) * n ** (len(left) + len(queue))
                    + solve(y, left, queue)[0]
                )
                for y, c in enumerate((n - model.ones[i], model.ones[i]))
            )

        @lru_cache(None)
        def solve(last, left, queue):
            if not left:
                if not queue:
                    return 0, None
                return process(queue[0], last, (), queue[1:]), queue[0]
            read = process(left[0], last, left[1:], queue), left[0]
            skip = solve(last, left[1:], (*queue, left[0]))[0], None
            return read if read[0] >= skip[0] else skip

        self.solve = solve
        self.starts = {}
        self.state = {}

    def optimum(self, start):
        if start not in self.starts:
            self.starts[start] = best(
                (self.solve(start, p, ())[0], p) for p in permutations(self.model.ids)
            )
        return self.starts[start]

    def choose(self, start, opened):
        if not self.model.total:
            return len(opened)
        if opened:
            left, queue = self.state[start, opened[:-1]]
            last = opened[-1][1]
        else:
            left = self.optimum(start)[1]
            queue = ()
            last = start
        while True:
            _, j = self.solve(last, left, queue)
            if j is not None:
                self.state[start, opened] = (
                    (left[1:], queue) if left else ((), queue[1:])
                )
                return j
            queue = (*queue, left[0])
            left = left[1:]


def independent(start, marks):
    """Maximum number of ordered disjoint contrasts, also achievable online."""
    value = 0
    for y in marks:
        if edge(start, y):
            value += 1
            start = None
        else:
            start = y
    return value


class Pairs:
    """Exact marginal policies when neither member of a pair may be reused."""

    def __init__(self, model):
        self.model = model
        n = model.total

        @lru_cache(None)
        def solve(last, left):
            if not left:
                return 0, None

            def choice(i):
                tail = tuple(j for j in left if i != j)
                score = 0
                for y, c in enumerate((n - model.ones[i], model.ones[i])):
                    closes = edge(last, y)
                    score += c * (
                        closes * n ** len(tail) + solve(None if closes else y, tail)[0]
                    )
                return score, i

            return best(choice(i) for i in left)

        self.solve = solve

        @lru_cache(None)
        def fixed(start):
            def cost(p):
                # Unnormalized probabilities of a pending error, success or no open case.
                a, b, c = int(start == 0), int(start == 1), int(start is None)
                value = 0
                for i in p:
                    correct = model.ones[i]
                    error = n - correct
                    a, b, c = (
                        (a + c) * error,
                        (b + c) * correct,
                        a * correct + b * error,
                    )
                    value = value * n + c
                return value, p

            return best(cost(p) for p in permutations(model.ids))

        self.fixed = fixed

    def choose(self, method, start, opened):
        if not self.model.total:
            return len(opened)
        if method == "pair_fixed":
            return self.fixed(start)[1][len(opened)]
        last = start
        for _, y in opened:
            last = None if edge(last, y) else y
        used = {i for i, y in opened}
        left = tuple(i for i in self.model.ids if i not in used)
        if method == "pair_adaptive":
            return self.solve(last, left)[1]
        if method not in ("pair_easy", "pair_hard", "pair_first", "pair_uncertain"):
            raise ValueError(method)
        if last is None:
            if method == "pair_first":
                return left[0]
            if method == "pair_uncertain":
                return min(
                    left, key=lambda i: abs(2 * self.model.ones[i] - self.model.total)
                )
            last = int(method == "pair_hard")
        return max(
            left, key=lambda i: -self.model.ones[i] if last else self.model.ones[i]
        )


def myopic_bound(model, start):
    """Reference upper bound for locally optimal moves, with the best tie-breaking."""

    @lru_cache(None)
    def solve(last, left, pool):
        if not pool or not left:
            return 0
        immediate = {j: sum(n * edge(last, row[j]) for row, n in pool) for j in left}
        now = max(immediate.values())
        return now + max(
            sum(
                solve(
                    y,
                    tuple(k for k in left if k != j),
                    tuple((r, c) for r, c in pool if r[j] == y),
                )
                for y in (0, 1)
            )
            for j in left
            if immediate[j] == now
        )

    return solve(start, model.ids, model.support)
