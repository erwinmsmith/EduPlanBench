from collections import defaultdict

import z3

from contrast import bank, history, order_mask, sat, sql


def certificate(X, n, rule="forward"):
    # Inputs with identical effect on every historical comparison are exchangeable.
    columns = defaultdict(list)
    edges = {w for r in X for w in r["C"]}
    for j in range(n):
        columns[tuple(w for w in edges if w & (1 << j))].append(j)
    reps = [max(v) for k, v in columns.items() if k]
    rem = {w: tuple(j for j in reps if w & (1 << j)) for w in edges}
    p = {j: z3.Int("order_" + str(j)) for j in reps}
    solver = z3.Solver()
    solver.add(z3.Distinct(*p.values()))
    factors = {}
    for i, r in enumerate(X):
        if r["C"] in factors:
            continue
        C = [rem[w] for w in r["C"]]
        decisions = {}
        for j in sorted({j for w in C for j in w}):
            d = z3.Bool("include_%d_%d" % (i, j))
            decisions[j] = d
        for j, d in decisions.items():
            if rule == "forward":
                solver.add(
                    d
                    == z3.Or(
                        [
                            z3.And(
                                [
                                    z3.Or(z3.Not(decisions[k]), p[k] > p[j])
                                    for k in w
                                    if k != j
                                ]
                            )
                            for w in C
                            if j in w
                        ]
                    )
                )
            elif rule == "reverse":
                solver.add(
                    d
                    == z3.Or(
                        [
                            z3.And(
                                [
                                    z3.And(decisions[k] == False, p[k] < p[j])
                                    for k in w
                                    if k != j
                                ]
                            )
                            for w in C
                            if j in w
                        ]
                    )
                )
        equal = (
            z3.Sum([z3.If(d, 1, 0) for d in decisions.values()])
            == r["minimal"].bit_count()
            if decisions
            else z3.BoolVal(True)
        )
        marker = z3.Bool("best_%d" % i)
        solver.add(z3.Implies(marker, equal))
        factors[r["C"]] = (marker, i)
    markers = [t[0] for t in factors.values()]
    result = solver.check(*markers)
    if result == z3.sat:
        m = solver.model()
        best_order = sorted(
            reps, key=lambda j: m.evaluate(p[j], model_completion=True).as_long()
        )
        return dict(
            status="sat",
            order=(
                [j for j in range(n) if j not in best_order] + best_order
                if rule == "reverse"
                else best_order + [j for j in range(n) if j not in best_order]
            ),
            core=[],
        )
    if result == z3.unsat:
        conflict = list(solver.unsat_core())
        for v in list(conflict):
            trial = [x for x in conflict if not x.eq(v)]
            if solver.check(*trial) == z3.unsat:
                conflict = trial
        return dict(
            status="unsat", order=[], core=[int(str(b).split("_")[1]) for b in conflict]
        )
    raise RuntimeError(result)


def reverse_filter(C, order):
    m = sum(1 << j for j in order)
    for j in order:
        v = m & ~(1 << j)
        if sat(C, v):
            m = v
    return m


def run(X, n):
    out = {}
    for method in ["forward", "reverse"]:
        cert = certificate(X, n, method)
        if cert["order"]:
            for x in X:
                m = (reverse_filter if method == "reverse" else order_mask)(
                    x["C"], cert["order"]
                )
                assert sat(x["C"], m) and m.bit_count() == x["minimal"].bit_count()
        print(method, cert["status"], cert["core"], flush=True)
        out[method] = cert
    return out


if __name__ == "__main__":
    for k in range(1, 7):
        print(k, flush=True)
        X = history([x for x in sql if x["task"] == k])
        run(X, len(bank[str(k)]["rows"]))
