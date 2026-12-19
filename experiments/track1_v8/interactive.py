from collections import Counter, defaultdict
from functools import lru_cache

import z3

from contrast import positions, sql
from core import dump, save


def bits(n):
    return tuple(positions(n))


class Lesson:
    def __init__(self, counts):
        self.counts = Counter(counts)
        self.h = tuple(sorted(self.counts))
        self.n = len(self.h[0])
        self.all = (1 << len(self.h)) - 1
        self.grouped = defaultdict(list)
        for j in range(self.n):
            col = sum(1 << i for i, x in enumerate(self.h) if x[j] == "1")
            if col and col != self.all:
                self.grouped[col].append(j)
        self.cols = {j: c for c, js in self.grouped.items() for j in js}
        self.decisions = {}

        @lru_cache(None)
        def dp(s):
            if s.bit_count() <= 1:
                return 0
            acts = defaultdict(list)
            for col, js in self.grouped.items():
                l = s & col
                r = s ^ l
                if l and r:
                    acts[min(l, r)].extend(js)
            vals = {k: dp(k) + dp(s ^ k) for k in acts}
            m = min(vals.values())
            self.decisions[s] = sorted(
                j for k, v in vals.items() if v == m for j in acts[k]
            )
            return sum(self.counts[self.h[i]] for i in positions(s)) + m

        self.total = dp(self.all)

    def consistent(self, filter_only=False):
        # If a state admits an ordered optimum after several different prefixes, a solution
        # after the latest prefix also works after the earlier ones. One chosen suffix suffices.
        clauses = []
        p = [z3.Int(f"p{i}") for i in range(self.n)]
        reach = {}
        jval = {}

        def state(s):
            if s not in reach:
                R = reach[s] = z3.Bool("R" + str(s))
                V = jval[s] = z3.Int("V" + str(s))
                viable = []
                for j in self.decisions[s]:
                    terms = [p[j] == V]
                    if filter_only:
                        terms.extend(
                            p[i] > p[j]
                            for i, b in self.cols.items()
                            if j != i and 0 < s & b < s
                        )
                    for b in (s & self.cols[j], s & ~self.cols[j]):
                        if b.bit_count() > 1:
                            state(b)
                            terms.extend([reach[b], jval[b] > V])
                    viable.append(z3.And(*terms))
                clauses.append(z3.Implies(R, z3.Or(*viable)))
            return reach[s]

        if self.all.bit_count() == 1:
            return dict(sat=True, order=list(range(self.n)), policy={})
        root = state(self.all)
        sl = z3.Solver()
        sl.add(z3.Distinct(*p), root, *clauses)
        status = sl.check()
        if status == z3.unsat:
            return dict(sat=False)
        if status != z3.sat:
            raise RuntimeError(status)
        m = sl.model()
        v = [m.eval(a, model_completion=True).as_long() for a in p]
        order = sorted(range(self.n), key=v.__getitem__)
        pick = {}

        def fill(s):
            if s.bit_count() < 2:
                return
            j = v.index(m.eval(jval[s]).as_long())
            assert j in self.decisions[s]
            pick[s] = j
            if filter_only:
                assert (
                    next(
                        i for i in order if i in self.cols and 0 < s & self.cols[i] < s
                    )
                    == j
                )
            fill(s & self.cols[j])
            fill(s & ~self.cols[j])

        fill(self.all)
        for x in self.h:
            y, path = self.route(x, policy=pick)
            assert y == x and [t[0] for t in path] == sorted(
                [t[0] for t in path], key=v.__getitem__
            )
        return dict(sat=True, order=order, policy=pick)

    def route(self, x, order=None, policy=None):
        S = self.all
        path = []
        while S.bit_count() > 1:
            if policy is not None:
                j = policy[S]
            elif order is not None:
                j = next(
                    i for i in order if i in self.cols and 0 < S & self.cols[i] < S
                )
            else:
                j = self.decisions[S][0]
            a = S.bit_count()
            S = S & self.cols[j] if x[j] == "1" else S & ~self.cols[j]
            path.append((j, x[j], a, S.bit_count()))
        return self.h[S.bit_length() - 1], path


def inspect():
    results = []
    proof = {}
    for cohort in [216, 326]:
        for k in range(1, 7):
            r = [
                x
                for x in sql
                if x["cohort"] == cohort and x["task"] == k and "behavior" in x
            ]
            cnt = Counter(x["behavior"] for x in r)
            t = Lesson(cnt)
            print(cohort, k, len(cnt), t.total, len(t.decisions), flush=True)
            fixed = t.consistent(True)
            arbitrary = fixed if fixed["sat"] else t.consistent(False)
            print("fixed", fixed["sat"], "flex", arbitrary["sat"], flush=True)
            assert sum(len(t.route(x)[1]) * freq for x, freq in cnt.items()) == t.total
            results.append(
                dict(
                    cohort=cohort,
                    task=k,
                    n=len(r),
                    patterns=len(cnt),
                    DP=t.total,
                    filter_can_tie=fixed["sat"],
                    arbitrary_skip_can_tie=arbitrary["sat"],
                )
            )
            proof[f"{cohort}_{k}"] = dict(
                conditional=t.decisions, filtered=fixed, arbitrary=arbitrary
            )
    save("order_test", results)
    dump("order_proofs", proof)


if __name__ == "__main__":
    inspect()
