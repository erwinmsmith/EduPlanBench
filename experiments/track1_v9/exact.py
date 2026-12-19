"""Optimize one fixed list per function, allowing arbitrary answer-dependent skips."""

from functools import cache

import z3
from core import save
from study import ORDER, load, write
from workshop import Workshop, collections, pattern


def fixed_budget(t, extra):
    solver = z3.Solver()
    rank = [z3.Int(f"pos{i}") for i in ORDER]
    solver.add(z3.Distinct(*rank))
    for x in rank:
        solver.add(x >= 1, x <= len(ORDER))

    @cache
    def start(state, budget):
        if not t.transitions(state):
            return len(ORDER) + 1
        v = z3.Int("start_%d_%d_%d" % (*state, budget))
        options = []
        for j, next_states in t.options[state].items():
            children = list(next_states.values())
            gap = (
                t.weight(state[0]) + sum(t.solve(a) for a in children) - t.solve(state)
            )
            if gap > budget:
                continue
            # Distribute the remaining excess cost across disjoint outcomes.
            live = [x for x in children if t.transitions(x)]
            for split in allocations(len(live), budget - gap):
                options.append(
                    z3.And(
                        v == rank[j],
                        *[rank[j] < start(x, b) for x, b in zip(live, split)],
                    )
                )
        solver.add(z3.Or(v == 0, *options))
        return v

    solver.add(start(t.root, extra) > 0)
    result = solver.check()
    start.cache_clear()
    if result == z3.unsat:
        return None
    if result != z3.sat:
        raise RuntimeError(solver.reason_unknown())
    model = solver.model()
    return tuple(sorted(ORDER, key=lambda j: model.eval(rank[j]).as_long()))


def allocations(n, total):
    if n == 0:
        yield ()
    elif n == 1:
        yield (total,)
    else:
        for b in range(total + 1):
            for v in allocations(n - 1, total - b):
                yield (b,) + v


def exact(t):
    best = t.solve(t.root)
    upper = t.fixed(ORDER)[0]
    for extra in range(upper - best + 1):
        order = fixed_budget(t, extra)
        if order is None:
            continue
        score, picked = t.fixed(order)
        assert score == best + extra
        assert (
            sum(t.counts[p] * len(t.trace(p, order, picked)) for p in t.bank) == score
        )
        return best, score, order, picked
    raise AssertionError("Instructor order should be feasible")


def run():
    groups = collections(load()[0])
    summary = []
    orders = []
    logs = []
    for k, arr in sorted(groups.items()):
        p = [pattern(a["behavior"], b["behavior"]) for a, b in arr]
        for unique in (0, 1):
            t = Workshop(sorted(set(p)) if unique else p)
            best, score, order, picked = exact(t)
            print(k, unique, best, score, flush=True)
            summary.append(
                dict(
                    fn=k,
                    unique=unique,
                    n=sum(t.weights),
                    patterns=len(t.bank),
                    dynamic=best,
                    fixed=score,
                    gap=score - best,
                )
            )
            orders.append(dict(fn=k, unique=unique, order=order))
            if not unique:
                for (a, b), case in zip(arr, p):
                    logs.append(
                        dict(
                            id=a["id"],
                            fn=k,
                            i=a["i"],
                            fixed=t.trace(case, order, picked),
                            dynamic=t.trace(case),
                        )
                    )
    save("exact", summary)
    write("exact_orders", orders)
    write("exact_paths", logs)


if __name__ == "__main__":
    run()
