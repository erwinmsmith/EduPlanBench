import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from core import group

sql = json.loads(Path("sql_records.json").read_text())
bank = json.loads(Path("sql_items.json").read_text())


def positions(m):
    while m:
        b = m & -m
        yield b.bit_length() - 1
        m ^= b


def constraints(X):
    V = set(X)
    V.add("1" * len(X[0]))
    return tuple(sorted({int(a, 2) ^ int(b, 2) for a, b in combinations(V, 2)}))


def sat(C, m):
    return all(w & m for w in C)


@lru_cache(None)
def select(C):
    if not C:
        return 0
    w = min(C, key=int.bit_count)
    z = {}
    for i in positions(w):
        r = tuple(x for x in C if not x & (1 << i))
        z.setdefault(r, 1 << i)
    return min((select(r) | b for r, b in z.items()), key=lambda a: (a.bit_count(), a))


def order_mask(C, order, prune=False):
    m = 0
    for i in order:
        if any((1 << i) & w and not m & w for w in C):
            m |= 1 << i
    if prune:
        for i in order[::-1]:
            if sat(C, m & ~(1 << i)):
                m &= ~(1 << i)
    return m


def bound(rows):
    # Exact fixed order: merge interchangeable actions; independent cases with only one outstanding action count once.
    len(rows[0]["hist"][-1]["behavior"])
    U = [t["C"] for t in rows]
    weights = Counter(U)

    @lru_cache(None)
    def dp(V):
        if not V:
            return 0, ()
        avail = 0
        for C, z in V:
            for w in C:
                avail |= w
        actions = {}
        for i in positions(avail):
            after = Counter()
            cost = 0
            for C, z in V:
                nxt = tuple(x for x in C if not (1 << i) & x)
                if nxt != C:
                    cost += z
                if nxt:
                    after[nxt] += z
            a = tuple(sorted(after.items()))
            if a not in actions or cost < actions[a][0]:
                actions[a] = cost, i
        opts = []
        for a, (cost, i) in actions.items():
            rest, tail = dp(a)
            opts.append((rest + cost, (i,) + tail))
        return min(opts)

    # On large instances derive an exact optimum using per-instance lower bounds plus branch and bound.
    return dp(tuple(sorted((k, w) for k, w in weights.items() if k)))


def history(rows):
    out = []
    for (pid, k), seq in group(rows, ("id", "task")).items():
        hist = []
        for x in seq:
            if "behavior" not in x:
                continue
            prev = hist[-1] if hist else None
            hist.append(x)
            if not prev or x["raw"] == prev["raw"]:
                continue
            C = constraints([r["behavior"] for r in hist])
            m = select(C)
            out.append(dict(id=pid, task=k, i=x["i"], hist=list(hist), C=C, minimal=m))
    return out


def collisions(X, n):
    groups = defaultdict(list)
    for r in X:
        if len(r["hist"]) < n:
            continue
        k = (r["task"], tuple((x["raw"], x["correct"]) for x in r["hist"][-n:]))
        groups[k].append(r)
    examples = []
    cnt = 0
    people = set()
    for k, V in groups.items():
        for a, b in combinations(V, 2):
            if a["id"] == b["id"]:
                continue
            cnt += 1
            shared = select(tuple(sorted(set(a["C"] + b["C"]))))
            if (
                a["minimal"].bit_count() != b["minimal"].bit_count()
                or shared.bit_count() > a["minimal"].bit_count()
            ):
                people.update([a["id"], b["id"]])
                examples.append(
                    [
                        a["task"],
                        a["id"],
                        a["i"],
                        b["id"],
                        b["i"],
                        a["minimal"].bit_count(),
                        b["minimal"].bit_count(),
                        shared.bit_count(),
                    ]
                )
    return dict(
        window=n,
        pairs=cnt,
        conflicts=len(examples),
        people=len(people),
        examples=examples,
    )


if __name__ == "__main__":
    for k in range(1, 7):
        r = [x for x in sql if x["task"] == k]
        X = history(r)
        print(
            k,
            len(X),
            Counter(x["minimal"].bit_count() for x in X),
            len(set(x["C"] for x in X)),
            len(bank[str(k)]["rows"]),
        )
        print(
            [
                tuple(collisions(X, n)[s] for s in ["pairs", "conflicts"])
                for n in [1, 2, 3]
            ]
        )
