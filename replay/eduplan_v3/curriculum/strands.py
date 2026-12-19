"""Continuity of adjacent corrections, allowing any number of restarts."""

import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..portfolio.source import load
from .audit import csv_file
from .core import Graph


def sections(order, links):
    """Count maximal runs connected by shared course concepts."""
    return int(bool(order)) + sum(
        a not in links[b] for a, b in itertools.pairwise(order)
    )


def twice(order, links):
    """Best arbitrary subsequence of two copies containing each case exactly once."""
    if not order:
        return 0
    cost = {(None, None, None): 0}
    for h in order:
        new = {}
        for (a, b, c), k in cost.items():
            for state, value in [
                ((h, b, c), k + int(a is None or a not in links[h])),
                ((a, b or h, h), k + int(c is None or c not in links[h])),
            ]:
                if state not in new or new[state] > value:
                    new[state] = value
        cost = new
    return min(
        k - int(a is not None and b is not None and a in links[b])
        for (a, b, c), k in cost.items()
    )


def optimal(cases, links):
    """Minimum directed path cover. No restriction on the order between runs."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    nodes = sorted(cases)
    n = len(nodes)
    edges = [
        (i, j)
        for i, p in enumerate(nodes)
        for j, h in enumerate(nodes)
        if p in links[h]
    ]
    m = len(edges)
    if not m:
        return nodes
    # A chain always has distinct cases. Every chosen edge must strictly
    # increase position. The position bound n follows from the number of cases.
    # A path uses at most |S|-1 internal adjacencies on every non-empty subset.
    # Pre-add this cut for each peer component to avoid exponential clique symmetries.
    groups = []
    left = set(range(n))
    while left:
        group = {min(left)}
        while True:
            new = {
                j for i, j in edges if i in group and nodes[j] in links[nodes[i]]
            } - group
            if not new:
                break
            group.update(new)
        left -= group
        if len(group) > 1:
            groups.append(group)
    A = lil_matrix((2 * n + m + len(groups), m + n), dtype=float)
    for t, group in enumerate(groups):
        for k, (i, j) in enumerate(edges):
            if i in group and j in group:
                A[2 * n + m + t, k] = 1
    for k, (i, j) in enumerate(edges):
        A[i, k] = 1
        A[n + j, k] = 1
        A[2 * n + k, k] = n
        A[2 * n + k, m + i] = 1
        A[2 * n + k, m + j] = -1
    res = milp(
        np.r_[-np.ones(m), np.zeros(n)],
        integrality=np.r_[np.ones(m), np.zeros(n)],
        bounds=Bounds(np.zeros(m + n), np.r_[np.ones(m), np.full(n, n - 1)]),
        constraints=LinearConstraint(
            A.tocsr(),
            -np.inf,
            np.r_[np.ones(2 * n), np.full(m, n - 1), [len(g) - 1 for g in groups]],
        ),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(res.message)
    nxt = {
        nodes[i]: nodes[j]
        for (i, j), v in zip(edges, res.x[:m], strict=True)
        if round(v)
    }
    order = []
    for first in sorted(set(nodes) - set(nxt.values())):
        h = first
        while h is not None:
            order.append(h)
            h = nxt.get(h)
    if sorted(order) != nodes or sections(order, links) != n + round(res.fun):
        raise RuntimeError("Invalid path cover")
    return order


def compatible(orders, links):
    """Can one hindsight permutation, freely filtered, attain each minimum?
    Process prefixes jointly. Cases of identical graph role and state membership
    are interchangeable. Stop at the first witness, without limiting search.
    """
    from functools import lru_cache

    cases = sorted(set().union(*map(set, orders)))
    goals = tuple(sections(order, links) for order in orders)
    live = [set(order) for order in orders]
    candidate = orders[-1]
    if all(
        sections([h for h in candidate if h in s], links) == n and set(candidate) >= s
        for s, n in zip(live, goals, strict=True)
    ):
        return True
    if not cases:
        return True
    # Adjacent vertices are interchangeable only with both directions present.
    types = defaultdict(list)
    for h in cases:
        key = (
            tuple(i for i, s in enumerate(live) if h in s),
            tuple(p == h or p in links[h] for p in cases),
            tuple(p == h or h in links[p] for p in cases),
        )
        types[key].append(h)
    seq = list(types.values())
    active = [k[0] for k in types]
    follows = [
        [i == j or v[0] in links[u[0]] for j, v in enumerate(seq)]
        for i, u in enumerate(seq)
    ]

    @lru_cache(None)
    def visit(left, tail, budget):
        if not any(left):
            return True
        for i, count in enumerate(left):
            if not count:
                continue
            after = list(tail)
            remaining = list(budget)
            for t in active[i]:
                remaining[t] -= int(tail[t] < 0 or not follows[i][tail[t]])
                after[t] = i
            if min(remaining) < 0:
                continue
            rest = list(left)
            rest[i] -= 1
            if visit(tuple(rest), tuple(after), tuple(remaining)):
                return True
        return False

    return visit(tuple(map(len, seq)), (-1,) * len(orders), goals)


def audit(folder):
    data = load(folder, "catalog")
    graphs = {k: Graph(g, data["materials"]) for k, g in data["graphs"].items()}
    summary = []
    for split in ("development", "validation", "fresh"):
        for panel in ("original", "course"):
            dest = folder / (split + "_" + panel)
            counts = Counter()
            examples = []
            with (dest / "trace.csv").open() as f:
                rows = list(csv.DictReader(f))
            cases = json.loads((dest / "cases.json").read_text())
            prior = {}
            for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
                g = graphs[row["graph"]]
                order = [h for h in g.order if case["grades"].get(h) == 0]
                one = sections(order, g.links)
                two = twice(order, g.links)
                plan = order if one <= 1 else optimal(order, g.links)
                best = sections(plan, g.links)
                if not best <= two <= one:
                    raise RuntimeError("Cost bounds violated")
                key = row["graph"], row["row"]
                earlier = prior.get(key)
                prior[key] = plan
                conflict = earlier is not None and not compatible(
                    [earlier, plan], g.links
                )
                counts.update(
                    states=1,
                    errors=int(bool(order)),
                    multiple=int(len(order) > 1),
                    single_runs=one,
                    two_runs=two,
                    optimal_runs=best,
                    single_loss=int(one > best),
                    two_loss=int(two > best),
                    updates=int(earlier is not None),
                    incompatible=int(conflict),
                )
                examples.append(
                    {
                        "state": i,
                        "plan": plan,
                        "single": one,
                        "double": two,
                        "minimum": best,
                        "conflict": conflict,
                    }
                )
            (dest / "strands.json").write_text(json.dumps(examples, sort_keys=True))
            summary.append(dict(split=split, panel=panel, **counts))
    csv_file(folder / "strands.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    audit(p.parse_args().folder)
