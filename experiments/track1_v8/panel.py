from functools import lru_cache

import z3

from contrast import bank, sql
from core import dump, group
from interactive import Lesson


def together(tasks, filter_only=False, *, finite=False):
    n = tasks[0].n

    # Only strict precedence matters. Any valid order can be compressed to
    # n ranks, so the finite retry solves the same problem as the integer one.
    def rank(name):
        return z3.BitVec(name, n.bit_length()) if finite else z3.Int(name)

    def earlier(a, b):
        return z3.ULT(a, b) if finite else a < b

    p = [rank("p%d" % i) for i in range(n)]
    sl = z3.SolverFor("QF_FD" if finite else "QF_IDL")
    if not finite:
        sl.set(timeout=20000)
    labels = []
    for ii, t in enumerate(tasks):
        if t.all.bit_count() < 2:
            continue
        seen = {}
        active = {}
        terms = []

        def require(s):
            if s in seen:
                return seen[s]
            v = seen[s] = rank("v_%d_%d" % (ii, s))
            on = active[s] = z3.Bool("a_%d_%d" % (ii, s))
            options = []
            for j in t.decisions[s]:
                cl = [v == p[j]]
                if filter_only:
                    cl.extend(
                        earlier(p[j], p[i])
                        for i, col in t.cols.items()
                        if j != i and 0 < s & col < s
                    )
                for b in [s & t.cols[j], s & ~t.cols[j]]:
                    if b.bit_count() > 1:
                        cl.append(earlier(v, require(b)))
                        cl.append(active[b])
                options.append(z3.And(*cl))
            terms.append(z3.Implies(on, z3.Or(*options)))
            return v

        require(t.all)
        sl.add(*terms)
        labels.append(active[t.all])
    result = sl.check(*labels)
    if result == z3.unsat:
        core = list(sl.unsat_core())
        for j in list(core):
            y = [x for x in core if not x.eq(j)]
            if sl.check(*y) == z3.unsat:
                core = y
        return dict(possible=False, conflict=[int(str(x).split("_")[1]) for x in core])
    if result != z3.sat:
        if not finite:
            return together(tasks, filter_only, finite=True)
        raise RuntimeError(f"Shared order unresolved: {sl.reason_unknown()}")
    m = sl.model()
    order = sorted(
        range(n), key=lambda j: m.eval(p[j], model_completion=True).as_long()
    )
    for t in tasks:
        pos = {j: i for i, j in enumerate(order)}

        @lru_cache(None)
        def valid(s, prev):
            if s.bit_count() == 1:
                return True
            if filter_only:
                available = [
                    next(i for i in order if i in t.cols and 0 < s & t.cols[i] < s)
                ]
            else:
                available = t.decisions[s]
            return any(
                j in t.decisions[s]
                and pos[j] > prev
                and valid(s & t.cols[j], pos[j])
                and valid(s & ~t.cols[j], pos[j])
                for j in available
            )

        assert valid(t.all, -1)
    return dict(possible=True, order=order)


def panels(k, name, unique=False):
    cases = group([r for r in sql if r["task"] == k and "behavior" in r], ("id",))
    n = len(bank[str(k)]["rows"])
    peer = [
        r["behavior"]
        for r in sql
        if r["cohort"] == 216 and r["task"] == k and "behavior" in r
    ]
    tasks = []
    seen = set()
    for u, v in cases.items():
        if name == "transfer" and v[0]["cohort"] != 326:
            continue
        initial = ["1" * n] if name == "personal" else peer
        for i in range(1, len(v) + 1):
            if i == len(v) and name == "transfer":
                continue
            w = initial + [x["behavior"] for x in v[:i]]
            weights = tuple(sorted(set(w) if unique else w))
            if weights in seen or len(set(w)) < 2:
                continue
            seen.add(weights)
            tasks.append(Lesson(weights))
    return tasks


def main():
    for name in ["personal", "transfer"]:
        for unique in [True, False]:
            out = []
            for k in range(1, 7):
                tasks = panels(k, name, unique)
                if not tasks:
                    continue
                print(name, unique, k, len(tasks), flush=True)
                result = together(tasks)
                print(
                    "arbitrary", result["possible"], result.get("conflict"), flush=True
                )
                if result["possible"] is False:
                    result["members"] = [
                        dict(tasks[j].counts) for j in result["conflict"]
                    ]
                out.append(dict(task=k, n=len(tasks), **result))
                dump("panel_" + name + str(int(unique)), out)


if __name__ == "__main__":
    main()
