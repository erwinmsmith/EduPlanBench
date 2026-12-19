"""Exact search over FIFO priorities using projections and integer Bellman losses."""

from functools import lru_cache

from .plan import members


def project(left, queue, j):
    """Outside the ordered subset the teacher is free to react at any time."""
    if j in queue:
        if queue[0] != j:
            return None
        return (), queue[1:] + left
    if j in left:
        pos = left.index(j)
        return left[pos + 1 :], queue + left[:pos]
    return left, queue


def optimum(planner):
    """Find the smallest feasible loss, certifying all smaller losses impossible.

    A full online execution projects to the same two passes on any subset.
    Partial orders here constrain only that subset. Feasibility for them is
    necessary for any extension. With the whole agenda there is no relaxation.
    """
    p = planner
    best = p.solve(p.start, "adaptive")[0]

    @lru_cache(None)
    def actions(s):
        def future(q):
            return p.solve(q, "adaptive")[0]

        return sorted(
            (future(s) - p.value(s, i, future), i) for i in members(p.left(s))
        )

    def possible(order, cap):
        @lru_cache(None)
        def loss(s, left, queue, limit):
            # With two unrestricted slots either order is possible. Deferral
            # of the first permits opening the second before the first.
            if len(left) + len(queue) <= 1 or (not queue and len(left) == 2):
                return 0
            bound = limit + 1
            for move_loss, j in actions(s):
                if move_loss >= bound:
                    break
                step = project(left, queue, j)
                if step is None:
                    continue
                v = move_loss
                for q in p.branches(s, j):
                    v += loss(q, *step, bound - v - 1)
                    if v >= bound:
                        break
                bound = min(bound, v)
            return bound

        valid = loss(p.start, order, (), cap) <= cap
        loss.cache_clear()
        return valid

    def insert(order, cap):
        if len(order) > 2 and not possible(order, cap):
            return None
        i = len(order)
        if i == len(p.ids):
            return order
        for pos in range(i, -1, -1):
            result = insert(order[:pos] + (i,) + order[pos:], cap)
            if result is not None:
                return result
        return None

    # Each loss is an integer number of examples in the empirical library.
    # A fixed sequence is a feasible upper bound on the minimum loss.
    for cap in range(best - p.fixed(0, 0)[0] + 1):
        order = insert((), cap)
        if order is not None:
            actual = p.defer(p.start, order, ())[0]
            if actual != best - cap:
                raise RuntimeError("Projected bound and full queue disagree")
            actions.cache_clear()
            return actual, order
    raise RuntimeError("Fixed policy must be attainable")
