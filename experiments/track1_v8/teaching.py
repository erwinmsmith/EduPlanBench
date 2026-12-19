"""Adaptive evidence gathering in a revision conference; scores depend only on actual evidence elicited."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from core import GOOD, N, eligible, group, jlog, records, sample, save

EVEN = tuple(range(10))


def category(before, old, long):
    return tuple(
        (1 if b == "0" else 3 if long and i in old else 2) for i, b in enumerate(before)
    )


# Each category is a bit. A four-way plan treats relapse separately.
def answer(g, y):
    if g == 1:
        return 1 if y == "1" else 2
    return 0 if y == "1" else (4 if g == 2 else 8)


def potential(g):
    return 3 if g == 1 else (4 if g == 2 else 8)


def observed(G, y):
    return tuple(answer(g, v) for g, v in zip(G, y))


def union(obs):
    out = 0
    for k in obs:
        out |= k
    return out


def subset(A):
    for j in range(N):
        if A & (1 << j):
            yield j


def planning(G, H):
    # A candidate program is a behavior vector. A posterior is all programs
    # agreeing with the examples already observed. No score thresholds.
    n = len(H)
    S = (1 << n) - 1
    M = 1 << N
    panels = [observed(G, h) for h in H]
    coverage = np.zeros((M, n), dtype=np.int16)
    for m in range(1, M):
        b = m & -m
        j = b.bit_length() - 1
        coverage[m, :] = coverage[m ^ b, :] | [a[j] for a in panels]
    need = coverage[-1, :]
    pending = (need[None, :] & ~coverage) != 0
    cost = np.stack(
        [
            np.sum(pending & ((coverage & potential(g)) != potential(g)), axis=1)
            for g in G
        ],
        axis=1,
    )
    fixed = {}
    # An order may skip a known redundant group. The information is unchanged
    # for scoring since all skipped elements would add nothing to coverage.
    for m in reversed(range(M)):
        fixed[m] = min(
            (
                (int(cost[m, j]) + fixed[m | 1 << j][0], (j,) + fixed[m | 1 << j][1])
                for j in range(N)
                if not (m >> j) & 1
            ),
            default=(0, ()),
        )
    positive = [sum(1 << i for i in range(n) if H[i][j] == "1") for j in EVEN]
    done = tuple(int(x) for x in need)

    @lru_cache(None)
    def opt(left, surv, seen):
        unresolved = sum(
            int(bool(v & ~seen)) for i, v in enumerate(done) if (surv >> i) & 1
        )
        if not unresolved:
            return 0, None
        options = []
        for j in subset(left):
            if potential(G[j]) & ~seen:
                nxt = left ^ (1 << j)
                yes = surv & positive[j]
                no = surv ^ yes
                if not yes and not (answer(G[j], "0") & ~seen):
                    continue
                if not no and not (answer(G[j], "1") & ~seen):
                    continue
                v1 = opt(nxt, yes, seen | answer(G[j], "1"))[0] if yes else 0
                v0 = opt(nxt, no, seen | answer(G[j], "0"))[0] if no else 0
                options.append((v1 + v0, j))
        val, j = min(options)
        return val + unresolved, j

    optimal = opt(M - 1, S, 0)[0]
    assert optimal <= fixed[0][0]

    def run(y, policy):
        seen = 0
        left = M - 1
        surv = S
        path = []
        priority = EVEN if policy == "Instructor" else fixed[0][1]
        while left:
            allowed = [
                j for j in priority if left & (1 << j) and potential(G[j]) & ~seen
            ]
            if not allowed:
                break
            action = None
            if policy == "Adaptive" and surv:
                action = opt(left, surv, seen)[1]
            if action is None:
                action = allowed[0]
            assert action in allowed
            j = action
            bit = answer(G[j], y[j])
            new = bit & ~seen
            path.append(dict(case=j, mark=y[j], event=bit, new=new))
            seen |= bit
            left ^= 1 << j
            surv &= positive[j] if y[j] == "1" else ~positive[j]
        for j in subset(left):
            bit = answer(G[j], y[j])
            assert not bit & ~seen
            path.append(dict(case=j, mark=y[j], event=bit, new=0))
        assert len({a["case"] for a in path}) == N and union(observed(G, y)) == seen
        return max((i + 1 for i, r in enumerate(path) if r["new"]), default=0), path

    for policy, val in [("Adaptive", optimal), ("Fixed", fixed[0][0])]:
        assert sum(run(y, policy)[0] for y in H) == val
    return run, optimal, fixed[0][0], fixed[0][1]


def evaluate():
    lookup = defaultdict(set)
    for x in records:
        if eligible(x):
            lookup[x["fn"], sample(x)].add(x["behavior"])
    groups = defaultdict(list)
    for (u, l, k), seq in group(records).items():
        past = set()
        for i, r in enumerate(seq):
            if not eligible(r):
                continue
            if r["feedback"] and i + 1 < len(seq) and eligible(seq[i + 1]):
                for long in (0, 1):
                    G = category(r["behavior"], past, long)
                    H = tuple(sorted(lookup[k, 1 - sample(r)] | {GOOD, r["behavior"]}))
                    groups[long, G, H].append((r, seq[i + 1]))
            past.update(j for j, v in enumerate(r["behavior"]) if v == "0")
    print("panels", len(groups), flush=True)
    out = []
    paths = []
    for (long, G, H), events in groups.items():
        run, optimal, fixed, priority = planning(G, H)
        for r, t in events:
            y = t["behavior"]
            e = dict(
                id=r["id"],
                lab=r["lab"],
                fn=r["fn"],
                i=r["i"],
                next_i=t["i"],
                condition=r["arm"],
                new_code=int(r["code"] != t["code"]),
                long=long,
                in_catalog=int(y in H),
                types=union(observed(G, y)).bit_count(),
                relapse=int(8 in observed(G, y)),
                new_failure=int(4 in observed(G, y)),
                fix=int(1 in observed(G, y)),
                persists=int(2 in observed(G, y)),
                catalog_cost=optimal,
                fixed_cost=fixed,
            )
            track = {}
            for policy in ["Instructor", "Fixed", "Adaptive"]:
                size, path = run(y, policy)
                e[policy] = size
                track[policy] = path
            paths.append(dict(meta=e, priority=priority, groups=G, paths=track))
            out.append(e)
    save("teaching_results", out)
    jlog("teaching_paths", paths)
    results = []
    for long in [0, 1]:
        for scoped in [
            "all",
            "changed",
            "unseen",
            "multiple",
            "lab03",
            "lab05",
            "lab06",
            "lab07",
        ]:
            d = [
                x
                for x in out
                if x["long"] == long
                and (
                    scoped == "all"
                    or (scoped == "changed" and x["new_code"])
                    or (scoped == "unseen" and not x["in_catalog"])
                    or (scoped == "multiple" and x["types"] > 1)
                    or x["lab"] == scoped
                )
            ]
            for p in ["Instructor", "Fixed", "Adaptive"]:
                results.append(
                    dict(
                        long=long,
                        scope=scoped,
                        policy=p,
                        n=len(d),
                        students=len(set(x["id"] for x in d)),
                        examples=sum(x[p] for x in d),
                        **{
                            "at_" + str(j): sum(x[p] <= j for x in d)
                            for j in range(1, N + 1)
                        },
                    )
                )
    save("teaching_summary", results)


if __name__ == "__main__":
    evaluate()
