"""Retrospective checks. These results are never policy observations."""

from collections import defaultdict

from .core import edges, maximum


def compatible(graphs):
    """Can *some* sequence of maxima keep every still valid edge?

    A complete constructive witness suffices. Only unresolved cases need MILP.
    """
    plans = []
    for graph in graphs:
        latest = maximum(graph)
        kept = plans[-1] & graph if plans else set()
        left = {x for x, b in kept}
        right = {b for x, b in kept}
        plan = kept | maximum(
            {(x, b) for x, b in graph if x not in left and b not in right}
        )
        if len(plan) != len(latest):
            return solve(graphs)
        plans.append(plan)
    return True


def solve(graphs):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    # One binary variable per date and (topic,case). Earlier anchors persist.
    # A lost edge cannot be kept. All other assignments must be carried forward.
    columns = [{e: None for e in sorted(g)} for g in graphs]
    count = 0
    for day in columns:
        for e in day:
            day[e] = count
            count += 1
    rows = []
    lower = []
    upper = []

    def add(row, lo, hi):
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    for i, day in enumerate(columns):
        need = len(maximum(day))
        add({j: 1 for j in day.values()}, need, need)
        groups = defaultdict(dict)
        for (x, b), j in day.items():
            groups[0, x][j] = 1
            groups[1, b][j] = 1
            if i and (x, b) in columns[i - 1]:
                add({columns[i - 1][x, b]: 1, j: -1}, -np.inf, 0)
        for row in groups.values():
            add(row, 0, 1)
    a, b, z = zip(*((i, j, w) for i, row in enumerate(rows) for j, w in row.items()))
    mat = coo_matrix((z, (a, b)), shape=(len(rows), count)).tocsc()
    res = milp(
        np.zeros(count),
        integrality=np.ones(count),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(mat, lower, upper),
    )
    if res.status == 2:
        return False
    if not res.success:
        raise RuntimeError(res.message)
    values = mat @ np.rint(res.x)
    if not (np.all(values >= lower) and np.all(values <= upper)):
        raise RuntimeError("Invalid compatibility certificate")
    return True


def memory_age(history, full, optimum):
    """Shortest span of recall evidence even if all touched CCIDs are supplied."""
    if not optimum:
        return 0
    days = sorted(history)
    by_day = {
        d: {(x, a) for a, delta in history[d].items() for x in delta} for d in days
    }
    low, high = 0, len(days) - 1
    while low < high:
        mid = (low + high + 1) // 2
        cues = set().union(*(by_day[d] for d in days[mid:]))
        subset = {(x, a, b) for x, a, b in full if (x, a) in cues}
        if len(maximum(edges(subset))) == optimum:
            low = mid
        else:
            high = mid - 1
    return days[-1] - days[low]
