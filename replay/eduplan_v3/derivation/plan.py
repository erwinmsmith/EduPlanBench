"""Exact policy search. Values are totals on all compatible papers, never rounded."""

from functools import lru_cache
from itertools import permutations


def members(bits):
    while bits:
        flag = bits & -bits
        yield flag.bit_length() - 1
        bits -= flag


class Planner:
    """State consists of successes, errors and the active case, all as bit sets."""

    start = (0, 0, 0)

    def __init__(self, graph, *, counts=None, papers=None, attempts=False):
        if (papers is None) == (counts is None):
            raise ValueError("Specify exactly one distribution")
        self.graph = graph
        self.ids = tuple(range(graph.n))
        self.attempts = attempts
        self.archive = papers is not None
        if counts is not None:
            if len(counts) != graph.n or any(
                len(row) != 2 or min(row) < 0 or not sum(row) for row in counts
            ):
                raise ValueError("Missing empirical frequencies")

            def mass(p, f):
                prod = 1
                for j, (no, yes) in enumerate(counts):
                    flag = 1 << j
                    prod *= yes if p & flag else no if f & flag else no + yes
                return prod
        else:
            if not papers or any(
                len(row) != graph.n or not set(row) <= {0, 1} for row in papers
            ):
                raise ValueError("Missing or invalid paper")
            support = tuple(sum(y << j for j, y in enumerate(row)) for row in papers)

            def mass(p, f):
                return sum(r & p == p and not r & f for r in support)

        self.mass = lru_cache(None)(mass)
        self.eligible = lru_cache(None)(graph.eligible)
        self.gain = lru_cache(None)(self._gain)
        self.branches = lru_cache(None)(self._branches)
        self.solve = lru_cache(None)(self._solve)
        self.fixed = lru_cache(None)(self._fixed)
        self.defer = lru_cache(None)(self._defer)
        self.priority = lru_cache(None)(self._priority)

    def left(self, s):
        return self.graph.full ^ (s[0] | s[1])

    @staticmethod
    def advance(s, j, y):
        bit = 1 << j
        return (s[0] | bit, s[1], bit) if y else (s[0], s[1] | bit, bit)

    def _gain(self, s, j):
        if not self.eligible(*s) & (1 << j):
            return 0
        return self.mass(s[0] if self.attempts else s[0] | 1 << j, s[1])

    def _branches(self, s, j):
        return tuple(q for y in (0, 1) if self.mass(*(q := self.advance(s, j, y))[:2]))

    def value(self, s, j, cont):
        return self.gain(s, j) + sum(cont(q) for q in self.branches(s, j))

    def _solve(self, s, method):
        options = tuple(members(self.left(s)))
        if not options:
            return 0, ()
        if method in ("greedy", "myopic", "two"):

            def first(q):
                return max((self.gain(q, i) for i in members(self.left(q))), default=0)

            immediate = [
                self.value(s, j, first) if method == "two" else self.gain(s, j)
                for j in options
            ]
            best = max(immediate)
            options = tuple(
                j for j, v in zip(options, immediate, strict=True) if v == best
            )
            if method == "greedy":
                options = options[:1]
        elif method != "adaptive":
            raise ValueError(method)
        values = [
            (self.value(s, j, lambda q: self.solve(q, method)[0]), j) for j in options
        ]
        best = max(v for v, j in values)
        return best, tuple(j for v, j in values if v == best)

    def _fixed(self, used, focus):
        # Average the next link over all marks on a fixed prefix.
        if used == self.graph.full:
            return 0, ()
        scores = [0] * self.graph.n
        p = used
        while True:
            f = used ^ p
            if self.mass(p, f):
                for j in members(self.eligible(p, f, focus)):
                    scores[j] += self.gain((p, f, focus), j)
            if not p:
                break
            p = (p - 1) & used

        def append(j):
            v, order = self.fixed(used | 1 << j, 1 << j)
            return v + scores[j], (j,) + order

        return max(map(append, members(self.graph.full ^ used)), key=lambda t: t[0])

    def _defer(self, s, left, queue):
        # Only one visit to each slot of the initial permutation. On the
        # second pass nothing can move ahead of an earlier deferred case.
        if not left:
            if not queue:
                return 0, False
            return self.value(
                s, queue[0], lambda q: self.defer(q, (), queue[1:])[0]
            ), False
        read = self.value(s, left[0], lambda q: self.defer(q, left[1:], queue)[0])
        skip = self.defer(s, left[1:], queue + left[:1])[0] if left[1:] or queue else -1
        return (skip, True) if skip > read else (read, False)

    def _priority(self):
        if self.archive and self.graph.n > 7:
            from .priority import optimum

            return optimum(self)
        return max(
            ((self.defer(self.start, p, ())[0], p) for p in permutations(self.ids)),
            key=lambda t: t[0],
        )

    def defer_step(self, s, left, queue):
        while left and self.defer(s, left, queue)[1]:
            queue += left[:1]
            left = left[1:]
        if left:
            return left[0], left[1:], queue
        return queue[0], (), queue[1:]

    def decision(self, method):
        left = self.priority()[1] if method == "defer" else ()
        queue = ()

        def choose(s):
            nonlocal left, queue
            if method == "defer":
                j, left, queue = self.defer_step(s, left, queue)
                return j
            if method == "fixed":
                return self.fixed(0, 0)[1][(s[0] | s[1]).bit_count()]
            if method == "catalog":
                return next(members(self.left(s)))
            return self.solve(s, method)[1][0]

        return choose

    def optima(self):
        fixed = self.fixed(0, 0)[0]
        defer = self.priority()[0]
        d = {
            k: self.solve(self.start, k)[0]
            for k in ("greedy", "myopic", "two", "adaptive")
        }
        if not (
            fixed <= defer <= d["adaptive"]
            and d["greedy"] <= d["myopic"] <= d["adaptive"]
            and d["two"] <= d["adaptive"]
        ):
            raise RuntimeError("Inconsistent policy values")
        return dict(fixed=fixed, defer=defer, **d)

    def release(self):
        for f in (
            self.mass,
            self.eligible,
            self.gain,
            self.branches,
            self.solve,
            self.fixed,
            self.defer,
            self.priority,
        ):
            f.cache_clear()
