"""Exact empirical policies. All costs count real answer inspections."""

from collections import defaultdict
from functools import lru_cache
from itertools import chain, permutations
from math import inf


def best_fixed(rows, need, options):
    """Subset DP. All unfinished histories must inspect the next scheduled case."""

    @lru_cache(None)
    def solve(left):
        if not left:
            return 0, ()
        live = [
            r for r in rows if need.difference(r[i] for i in options if i not in left)
        ]
        if not live:
            return 0, left
        if all(need.difference(r[i] for i in options) for r in live):
            return len(live) * len(left), left
        choices = []
        # Identical response columns on unfinished records are interchangeable.
        seen = set()
        for i in left:
            column = tuple(r[i] for r in live)
            if column in seen:
                continue
            seen.add(column)
            v, tail = solve(tuple(j for j in left if j != i))
            choices.append((v + len(live), (i, *tail)))
        return min(choices)

    return solve(options)


def optimum(rows, need, n):
    """Once a binary mark has been retrieved, at most one direction remains.

    Along each unfinished branch the subsequent marks are identical, so a
    permutation per first answer suffices for a fully adaptive optimum.
    """
    ids = tuple(range(n))
    f, order = best_fixed(rows, need, ids)
    d = f
    branches = (order, order[1:], order[1:])
    if len(need) == 2 and n >= 3 and len(set(rows)) > 1 and f > 2 * len(rows):
        for i in ids:
            tails = []
            cost = len(rows)
            for y in (0, 1):
                pool = [r for r in rows if r[i] == y]
                v, o = best_fixed(pool, need - {y}, tuple(j for j in ids if j != i))
                tails.append(o)
                cost += v
            if cost < d:
                d = cost
                branches = ((i,), *tails)
    return f, d, order, branches


def run(ys, need, order, branches=None):
    opened = []
    while need and len(opened) < len(ys):
        if branches is None:
            i = order[len(opened)]
        elif not opened:
            i = branches[0][0]
        else:
            i = branches[1 + ys[opened[0]]][len(opened) - 1]
        opened.append(i)
        need = need - {ys[i]}
    return tuple(opened)


def delete_bound(rows, need, f, d):
    """Best single pass even if a still useful case can be skipped at will.

    Give the filter the entire empirical support. It may skip conditionally,
    but must prove a valid review for each row. A negative finding requires
    every inspection. Only invoke when the ordinary order loses.
    """
    if f == d:
        return f
    n = len(rows[0])
    value = f
    # Try the two optimal branch orders before exhaustive enumeration. If
    # either attains the adaptive lower bound with deletion, the proof is done.
    if all((y,) * n in rows for y in (0, 1)):
        return f
    tree = optimum(rows, need, n)[-1]
    preferred = [(*tree[0][:1], *tail) for tail in tree[1:]]
    for order in chain(preferred, permutations(range(n))):

        @lru_cache(None)
        def solve(pos, pool, remaining, skipped, order=order):
            if not pool or not remaining:
                return 0
            if pos == n:
                return inf if skipped else 0
            i = order[pos]
            read = len(pool) + sum(
                solve(
                    pos + 1,
                    tuple(r for r in pool if r[i] == y),
                    remaining - {y},
                    skipped,
                )
                for y in (0, 1)
            )
            return min(read, solve(pos + 1, pool, remaining, True))

        value = min(value, solve(0, tuple(rows), frozenset(need), False))
        if value == d:
            break
    return value


class Policies:
    """Fit on previous cohorts. On unseen menus use course-local case order."""

    def __init__(self, train):
        self.rows = defaultdict(list)
        for e in train:
            self.rows[e.bank].append(e.answers)
        self.cache = {}

    def choose(self, kind):
        def select(menu, need, opened):
            ids = menu.cases
            key = (menu.course, menu.topic, ids)
            if kind == "chronological":
                return ids[len(opened)]
            if (key, need) not in self.cache:
                self.cache[key, need] = optimum(self.rows.get(key, ()), need, len(ids))
            _, _, order, tree = self.cache[key, need]
            partial = [(ids.index(i), y) for i, y in opened]
            if kind == "fixed":
                j = order[len(partial)]
            elif kind in ("adaptive", "rescan"):
                j = (
                    tree[0][0]
                    if not opened
                    else tree[1 + opened[0][1]][len(partial) - 1]
                )
            else:
                raise ValueError(kind)
            if kind == "rescan":
                # Unrestricted state-dependent filtering of a repeatedly scanned
                # list can realize any policy by admitting just its chosen action.
                return next(i for i in ids if i == ids[j])
            return ids[j]

        return select
