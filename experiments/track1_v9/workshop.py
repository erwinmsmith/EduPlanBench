"""Plan an interactive contrast lesson over an archive of real revision pairs."""

from collections import Counter, defaultdict
from functools import cache
from itertools import product

import z3
from clinic import panel
from core import save
from study import ORDER, TYPES, hint, load, read_json, write

LABELS = {e: 1 << i for i, e in enumerate(TYPES)}
LABELS["11"] = 0

for first, second in list(product(tuple(LABELS), repeat=2)):
    LABELS[first + second] = LABELS[first] | (LABELS[second] << 3)


def need(p):
    bits = 0
    for e in p:
        bits |= LABELS[e]
    return bits


def pattern(x, y):
    return tuple(a + b for a, b in zip(x, y))


def bit_indices(n):
    while n:
        a = n & -n
        yield a.bit_length() - 1
        n ^= a


class Workshop:
    def __init__(self, patterns):
        self.counts = Counter(patterns)
        self.bank = sorted(self.counts)
        self.columns = []
        for j in ORDER:
            by = defaultdict(int)
            for i, p in enumerate(self.bank):
                by[p[j]] |= 1 << i
            self.columns.append(dict(by))
        self.root = ((1 << len(self.bank)) - 1, 0)
        self.weights = [self.counts[p] for p in self.bank]
        self.need = [need(p) for p in self.bank]
        self.options = {}
        self.best = {}
        self.data = {}

    def transitions(self, state):
        if state in self.options:
            return self.options[state]
        s, seen = state
        ways = {}
        if s.bit_count() != 1 or self.need[s.bit_length() - 1] & ~seen:
            for j in ORDER:
                outs = {
                    e: (s & mask, seen | LABELS[e])
                    for e, mask in self.columns[j].items()
                    if s & mask
                }
                if state not in outs.values():
                    ways[j] = outs
        self.options[state] = ways
        return ways

    def weight(self, s):
        return sum(self.weights[i] for i in bit_indices(s))

    def solve(self, state):
        if state in self.data:
            return self.data[state]
        ways = self.transitions(state)
        if not ways:
            assert state[0].bit_count() == 1
            return 0
        scores = {
            j: sum(self.solve(child) for child in out.values())
            for j, out in ways.items()
        }
        low = min(scores.values())
        self.best[state] = [j for j in ways if scores[j] == low]
        self.data[state] = self.weight(state[0]) + low
        return self.data[state]

    def fixed(self, order):
        # Allow *any* conditional deletions, even of informative examples.
        picked = {}

        @cache
        def go(state, t):
            ways = self.transitions(state)
            if not ways:
                return 0
            if t == len(order):
                return float("inf")
            skip = go(state, t + 1)
            j = order[t]
            if j not in ways:
                return skip
            ask = self.weight(state[0]) + sum(
                go(child, t + 1) for child in ways[j].values()
            )
            if ask <= skip:
                picked[state, t] = j
            return min(skip, ask)

        total = go(self.root, 0)
        go.cache_clear()
        return total, picked

    def trace(self, p, order=None, picked=None):
        seq = []
        s = self.root
        t = 0
        while self.transitions(s):
            if order is None:
                j = self.best[s][0]
            else:
                while (s, t) not in picked:
                    t += 1
                j = order[t]
                t += 1
            assert j not in seq
            seq.append(j)
            s = self.options[s][j][p[j]]
        assert self.bank[s[0].bit_length() - 1] == p
        assert need(p) == need([p[j] for j in seq])
        return seq

    def feasible(self, reverse=False):
        # Integer ranks with a shared suffix per state. For a given state, a
        # suffix valid after its latest prefix works after earlier prefixes.
        # The second encoding instead computes the latest feasible first rank.
        solver = z3.Solver()
        order = [z3.Int(f"p{j}") for j in ORDER]
        solver.add(z3.Distinct(*order))
        for j in order:
            solver.add(j >= 1, j <= len(order))

        @cache
        def encode(state):
            if state not in self.best:
                return len(ORDER) + 1
            s, d = state
            v = z3.Int(f"v{s}_{d}")
            clauses = []
            for j in self.best[state]:
                later = [encode(x) for x in self.options[state][j].values()]
                if reverse:
                    clauses.append(
                        z3.If(z3.And(*[order[j] < a for a in later]), order[j], 0)
                    )
                else:
                    clauses.append(z3.And(v == order[j], *[v < a for a in later]))
            if reverse:
                solver.add(
                    z3.Or(*[v == expr for expr in clauses]),
                    *[v >= expr for expr in clauses],
                )
            else:
                solver.add(z3.Or(v == 0, *clauses))
            return v

        solver.add(encode(self.root) > 0)
        result = solver.check()
        assert result in (z3.sat, z3.unsat)
        if result == z3.unsat:
            return None
        m = solver.model()
        return tuple(sorted(ORDER, key=lambda j: m.eval(order[j]).as_long()))


def collections(events):
    batches, _ = panel(events)
    groups = defaultdict(list)
    for members in batches.values():
        for a, b, _, _ in members:
            groups[a["fn"]].append((a, b))
    return groups


def run():
    records, _, _, checks = load()
    by = collections(records)
    results = []
    proofs = []
    paths = []
    tests = read_json("class_tests")
    for k, arr in sorted(by.items()):
        patterns = [pattern(a["behavior"], b["behavior"]) for a, b in arr]
        print(k, len(patterns), len(set(patterns)), flush=True)
        for unique in [0, 1]:
            t = Workshop(sorted(set(patterns)) if unique else patterns)
            best = t.solve(t.root)
            natural, pick = t.fixed(ORDER)
            assert (
                sum(t.counts[p] * len(t.trace(p, ORDER, pick)) for p in t.bank)
                == natural
            )
            order = t.feasible()
            if order is None:
                assert t.feasible(reverse=True) is None
            else:
                assert t.fixed(order)[0] == best
            assert sum(t.counts[p] * len(t.trace(p)) for p in t.bank) == best
            results.append(
                dict(
                    fn=k,
                    unique=unique,
                    n=sum(t.weights),
                    patterns=len(t.bank),
                    dynamic=best,
                    original_with_skips=natural,
                    fixed_can_tie=int(order is not None),
                )
            )
            proofs.append(dict(fn=k, unique=unique, order=order))
            print(unique, best, natural, order is not None, flush=True)
            if unique:
                continue
            for (a, b), p in zip(arr, patterns):
                seq = t.trace(p)
                steps = [
                    dict(
                        case=j + 1,
                        inputs=tests[k][j]["inputs"],
                        expected=tests[k][j]["result"],
                        result=p[j],
                        action=TYPES.get(p[j], "preserved"),
                    )
                    for j in seq
                ]
                paths.append(
                    dict(
                        fn=k,
                        id=a["id"],
                        i=a["i"],
                        next_i=b["i"],
                        hint=hint(a, checks),
                        steps=steps,
                    )
                )
    save("workshop", results)
    write("workshop_paths", paths)
    write("orders", proofs)


if __name__ == "__main__":
    run()
