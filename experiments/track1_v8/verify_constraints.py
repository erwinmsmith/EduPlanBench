"""Cross-check feasibility with a rank-based recurrence using the original columns including duplicates.
For an optimal tree on state S, the latest possible first action maximizes among questions
whose two subtrees can still start after it. A feasible prefix never needs a later first
action than this value. This procedure tests a given fixed ordering independently.
"""

import json
from functools import lru_cache

import z3

from core import save
from panel import panels


def follows(t, order):
    assert sorted(order) == list(range(t.n))
    pos = {j: i for i, j in enumerate(order)}

    @lru_cache(None)
    def last(s):
        if s.bit_count() < 2:
            return t.n
        return max(
            [
                pos[j]
                for j in t.decisions[s]
                if pos[j] < min(last(s & t.cols[j]), last(s & ~t.cols[j]))
            ],
            default=-1,
        )

    return last(t.all) >= 0


def independent(trees):
    # Find some shared order on each minimal witness, including arbitrary feedback-dependent skips.
    n = trees[0].n
    s = z3.SolverFor("QF_FD")
    b = n.bit_length() + 1
    p = [z3.BitVec("rank%d" % i, b) for i in range(n)]
    for x in p:
        s.add(z3.UGT(x, 0), z3.ULE(x, n))
    for q, t in enumerate(trees):

        @lru_cache(None)
        def last(S):
            if S.bit_count() == 1:
                return z3.BitVecVal(n + 1, b)
            v = z3.BitVec(f"L{q}_{S}", b)
            s.add(
                z3.Or(
                    v == 0,
                    *[
                        z3.And(
                            v == p[j],
                            z3.ULT(v, last(S & t.cols[j])),
                            z3.ULT(v, last(S & ~t.cols[j])),
                        )
                        for j in t.decisions[S]
                    ],
                )
            )
            return v

        s.add(z3.UGT(last(t.all), 0))
    return s.check()


def verify():
    result = []
    for name in ["personal", "transfer"]:
        for distinct in [True, False]:
            tables = json.load(open("panel_" + name + str(int(distinct)) + ".json"))
            for r in tables:
                k = r["task"]
                ts = panels(k, name, distinct)
                assert len(ts) == r["n"]
                if r["possible"] is None:
                    raise ValueError(f"Unresolved order for {name=}, {distinct=}, {k=}")
                if r["possible"]:
                    assert all(follows(t, r["order"]) for t in ts)
                else:
                    chosen = [ts[j] for j in r["conflict"]]
                    assert [dict(t.counts) for t in chosen] == r["members"]
                    assert independent(chosen) == z3.unsat
                result.append(
                    dict(
                        bank=name,
                        distinct=int(distinct),
                        task=k,
                        profiles=len(ts),
                        shared_order=int(r["possible"]),
                        proof_profiles=len(r.get("conflict", [])),
                    )
                )
                print(name, distinct, k, r["possible"], flush=True)
    save("certified", result)


if __name__ == "__main__":
    verify()
