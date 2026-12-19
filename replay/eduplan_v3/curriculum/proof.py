"""Certificates for a fixed permutation with unrestricted skips and parent choice."""

from functools import lru_cache

from .core import common_order


def minimum_order(reviews):
    """Search all minimum-start permutations without enumerating permutations.

    Every non-source error needs an earlier neighbour. In a cold source group
    only the first member may lack one. Move a ready case forward whenever this
    consumes no new nontrivial free start. Otherwise branch on the first such
    start, caching identical remainders. There is no depth or trial cutoff.
    """
    reviews = list(reviews)
    sources = set()
    rules = []
    for r in reviews:
        free = set().union(*r.sources)
        rules.append({h: frozenset(ps) for h, ps in r.parents.items() if h not in free})
        sources.update(frozenset(s) for s in r.sources if len(s) > 1)
    order, blocked = common_order(rules)
    if blocked:
        return None
    nodes = frozenset(set(order).union(*sources))
    parents = {h: set() for h in nodes}
    roots = {h: set() for h in nodes}
    for rule in rules:
        for h, ps in rule.items():
            parents[h].add(ps)
    for s in sources:
        for h in s:
            roots[h].add((s, frozenset(reviews[0].graph.links[h].keys() & s)))

    @lru_cache(None)
    def solve(rest):
        if not rest:
            return ()
        ready = set()
        start = set()
        for h in rest:
            if any(ps <= rest for ps in parents[h]):
                continue
            if any(not s <= rest and ps <= rest for s, ps in roots[h]):
                continue
            if any(s <= rest for s, ps in roots[h]):
                start.add(h)
            else:
                ready.add(h)
        if ready:
            suffix = solve(rest - ready)
            return None if suffix is None else (*sorted(ready), *suffix)
        for h in sorted(start):
            suffix = solve(rest - {h})
            if suffix is not None:
                return (h, *suffix)
        return None

    prefix = solve(nodes)
    if prefix is None:
        return None
    remaining = set().union(*(r.grades.keys() for r in reviews)) - nodes
    solution = (*prefix, *sorted(remaining))
    for r in reviews:
        if r.fixed(solution)["starts"] != len(r.sources):
            raise RuntimeError("Invalid common minimum certificate")
    return solution


def conflicts(reviews):
    """One course graph. Give each state all observed cases, including unused positives."""
    result = {}
    for label, opts in (
        ("ground", {}),
        ("recall_first", {"recall_first": True}),
        ("shortest", {"shortest": True}),
    ):
        rules = [r.constraints(**opts) for r in reviews]
        _order, blocked = common_order(rules)
        if blocked:
            result[label] = {
                h: {
                    "allowed": ps,
                    "state": next(
                        i for i, m in enumerate(rules) if m.get(h) == frozenset(ps)
                    ),
                }
                for h, ps in blocked.items()
            }
        else:
            result[label] = {}
    result["minimum"] = minimum_order(reviews) is None
    return result
