"""Exploratory follow-up. Keep a pending case for each narrower procedure.

Two separate ledgers are reported. Never count one pair twice in a combined
score. Each projection retains the same one-pass deletion guarantee.
"""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import permutations

from .core import simulate
from .orders import best, edge, independent


def advance(state, k, y):
    pending = list(state)
    reward = [0, 0]
    for thread in (0, k) if k else (0,):
        closes = edge(state[thread], y)
        reward[int(thread == 0)] = closes
        pending[thread] = None if closes else y
    return tuple(pending), tuple(reward)


def background(cases, old, labels):
    """Most recent known grade per operation. Break co-release ties by course order."""
    names = sorted({labels[i]["operation"] for i in cases if labels[i]["operation"]})
    indices = {name: j + 1 for j, name in enumerate(names)}
    keys = tuple(indices.get(labels[i]["operation"], 0) for i in cases)
    past = tuple(
        min(
            ((lag, i, y) for i, y, lag in old if labels[i]["operation"] == name),
            default=(None, None, None),
        )
        for name in names
    )
    return keys, past


class Strands:
    def __init__(self, m, keys):
        self.keys = keys
        self.model = m
        n = m.total
        self.projections = tuple(
            tuple(j for j, k in enumerate(keys) if k == index)
            for index in sorted(set(keys) - {0})
        )

        @lru_cache(None)
        def expected(start, order):
            a, b, c = int(start == 0), int(start == 1), int(start is None)
            score = 0
            for j in order:
                p = m.ones[j]
                a, b, c = (a + c) * (n - p), (b + c) * p, a * p + b * (n - p)
                score = score * n + c
            return score * n ** (m.n - len(order))

        @lru_cache(None)
        def fixed(state):
            def value(perm):
                focused = sum(
                    expected(state[k], tuple(i for i in perm if i in members))
                    for k, members in enumerate(self.projections, 1)
                )
                return (focused, expected(state[0], perm)), perm

            return best(value(perm) for perm in permutations(m.ids))

        @lru_cache(None)
        def plan(state, left, myopic):
            if not left:
                return (0, 0), None
            options = []
            for j in left:
                rest = tuple(i for i in left if i != j)
                now = [0, 0]
                total = [0, 0]
                for y, c in enumerate((n - m.ones[j], m.ones[j])):
                    nxt, gain = advance(state, keys[j], y)
                    cont = plan(nxt, rest, myopic)[0]
                    for t in (0, 1):
                        now[t] += gain[t] * c
                        total[t] += c * (gain[t] * n ** len(rest) + cont[t])
                options.append((tuple(now), tuple(total), j))
            top = max(x[0] for x in options)
            return best((v, j) for gain, v, j in options if not myopic or gain == top)

        self.plan = plan
        self.fixed = fixed

    def choose(self, initial, policy, opened):
        if not self.model.total:
            return len(opened)
        if policy == "fixed":
            return self.fixed(initial)[1][len(opened)]
        state = initial
        for i, y in opened:
            state, _ = advance(state, self.keys[i], y)
        left = tuple(i for i in self.model.ids if i not in dict(opened))
        return self.plan(state, left, policy == "myopic")[1]

    def evaluate(self, initial, trace):
        general = independent(initial[0], tuple(y for j, y in trace))
        focused = sum(
            independent(initial[k], tuple(y for j, y in trace if j in members))
            for k, members in enumerate(self.projections, 1)
        )
        return focused, general


def evaluate_menu(model, pairs, labels, episodes, summary, by_person):
    obj = None
    for owner, e in episodes:
        keys, anchors = background(e.menu.cases, e.old, labels)
        if obj is None:
            obj = Strands(model, keys)
        for h, c in Counter(h for i, h, lag in e.old).items():
            state = (h, *(y for lag, i, y in anchors))
            w = Fraction(c, len(e.old))
            for policy in ("fixed", "myopic", "planned", "general_only"):

                def select(_start, opened, policy=policy, state=state, obj=obj):
                    if policy == "general_only":
                        return pairs.choose("pair_adaptive", _start, opened)
                    return obj.choose(state, policy, opened)

                trace = simulate(e.answers, h, select)
                focused, general = obj.evaluate(state, trace)
                for k, v in (("focused", focused), ("general", general)):
                    summary[policy][k] += w * v
                    by_person[owner][policy, k] += w * v


def report(summary, by_person, head, reports):
    for policy in ("fixed", "myopic", "planned", "general_only"):
        stats = {k: float(summary[policy][k]) for k in ("focused", "general")}

        def score(row, key):
            return row[key, "focused"], row[key, "general"]

        decisions = [
            (score(row, policy), score(row, "fixed")) for row in by_person.values()
        ]
        reports["strands"].append(
            {
                **head,
                "policy": policy,
                **stats,
                "won": sum(a > b for a, b in decisions),
                "lost": sum(a < b for a, b in decisions),
                "tied": sum(a == b for a, b in decisions),
            }
        )
