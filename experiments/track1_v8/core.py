import csv
import gzip
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

records = json.loads(Path("records.json").read_text())
N = 10
GOOD = "1" * N
DEV = ["lab03", "lab05"]
LATER = ["lab06", "lab07"]


def sample(x):
    return int(x["id"], 16) % 2


def eligible(x):
    return len(x["behavior"]) == N and bool(x["code"])


def group(rows, fields=("id", "lab", "fn")):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in fields)].append(r)
    return {k: sorted(v, key=lambda x: x["i"]) for k, v in g.items()}


def save(path, rows):
    with open(path + ".csv", "w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(path, v):
    Path(path + ".json").write_text(
        json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def jlog(path, rows):
    with gzip.open(path + ".jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def info(S, j):
    return len({x[j] for x in S}) == 2


def branches(S, j):
    left = tuple(x for x in S if x[j] == "0")
    right = tuple(x for x in S if x[j] == "1")
    return left, right


def feasible(S):
    return [j for j in range(N) if info(S, j)]


def play(model, target):
    S = model.S
    trace = []
    while len(S) > 1:
        j = model.action(S)
        assert info(S, j)
        n = len(S)
        S = tuple(x for x in S if x[j] == target[j])
        trace.append([j, target[j], n, len(S)])
    return S[0], trace


class Fixed:
    def __init__(self, S, order):
        self.S = S
        self.order = order

    def action(self, S):
        return next(j for j in self.order if info(S, j))


class Tree:
    def __init__(self, S, choice):
        self.S = S
        self.choice = choice

    def action(self, S):
        return self.choice[S]


def optimal_tree(count):
    # Decision tree minimizes total probe count over actual observations.
    # Separate minimax solution, no weighting of cost vs errors.
    S = tuple(sorted(count))
    choose = {}
    short = {}

    @lru_cache(None)
    def dp(V):
        if len(V) <= 1:
            return 0, 0
        scored = []
        for j in feasible(V):
            L, R = branches(V, j)
            x, w = dp(L)
            y, z = dp(R)
            scored.append((x + y, 1 + max(w, z), j))
        m, _, choose[V] = min(scored)
        best, _, short[V] = min((w, c, j) for c, w, j in scored)
        return sum(count[v] for v in V) + m, best

    m, w = dp(S)
    return Tree(S, choose), Tree(S, short), m, w


def optimal_order(count):
    # After asking the coordinates in subset M, a learner's residual class depends
    # only on M, even when single-valued probes were skipped. Thus there is an
    # exact subset DP over all 10! orders.
    S = tuple(sorted(count))

    @lru_cache(None)
    def dp(blocks):
        # blocks are all unresolved equivalence classes. Only varying columns cost.
        if not blocks:
            return 0, ()
        candidates = []
        for j in range(N):
            parts = []
            cost = 0
            made = False
            for V in blocks:
                if not info(V, j):
                    parts.append(V)
                    continue
                made = True
                cost += sum(count[x] for x in V)
                parts.extend(B for B in branches(V, j) if len(B) > 1)
            if not made:
                continue
            rest, tail = dp(tuple(sorted(parts)))
            candidates.append((cost + rest, (j,) + tail))
        return min(candidates)

    cost, order = dp((S,) if len(S) > 1 else ())
    order += tuple(j for j in range(N) if j not in order)
    return Fixed(S, order), cost


def induced(S):
    # Full current graded cases are a shortcut when available.
    return Fixed(tuple(sorted(S)), tuple(range(N)))


def evaluate(rows, train, tag):
    d = group([x for x in rows if eligible(x)], ("lab", "fn"))
    h = group([x for x in train if eligible(x)], ("lab", "fn"))
    outputs = []
    paths = []
    solutions = {}
    for (lab, fn), cases in sorted(d.items()):
        if (lab, fn) not in h:
            continue
        seen = Counter(x["behavior"] for x in h[lab, fn])
        t, w, tot, worst = optimal_tree(seen)
        f, ft = optimal_order(seen)
        natural = induced(seen)
        assert sum(len(play(t, x)[1]) * freq for x, freq in seen.items()) == tot
        assert sum(len(play(f, x)[1]) * freq for x, freq in seen.items()) == ft
        assert max(len(play(w, x)[1]) for x in seen) == worst
        solutions[fn] = dict(
            order=f.order, frequencies=seen, DPtotal=tot, DPfixed=ft, worst=worst
        )
        for policy, model in [
            ("Instructor", natural),
            ("BestFixed", f),
            ("Conditional", t),
            ("WorstCase", w),
        ]:
            tr = []
            for c in cases:
                x = c["behavior"]
                pred, v = play(model, x)
                row = dict(
                    tag=tag,
                    lab=lab,
                    fn=fn,
                    policy=policy,
                    id=c["id"],
                    i=c["i"],
                    actual=x,
                    pred=pred,
                    steps=len(v),
                    exact=int(x == pred),
                    missed=sum(a == "0" and b == "1" for a, b in zip(x, pred)),
                    extra=sum(b == "0" and a == "1" for a, b in zip(x, pred)),
                    premature=int(pred == GOOD and x != GOOD),
                    failed=int(x != GOOD),
                    path=v,
                )
                paths.append(row)
                tr.append(row)
            outputs.append(
                dict(
                    tag=tag,
                    lab=lab,
                    fn=fn,
                    train_patterns=len(seen),
                    policy=policy,
                    learners=len(set(c["id"] for c in cases)),
                    n=len(cases),
                    worst=max(y["steps"] for y in tr),
                    **{
                        k: sum(y[k] for y in tr)
                        for k in [
                            "steps",
                            "exact",
                            "failed",
                            "missed",
                            "extra",
                            "premature",
                        ]
                    },
                )
            )
    return outputs, paths, solutions


def run(labs, stem):
    x = [r for r in records if r["lab"] in labs]
    a = [r for r in x if not sample(r)]
    b = [r for r in x if sample(r)]
    out = []
    paths = []
    sol = {}
    for tag, test, train in [("bound", a, a), ("separated", b, a)]:
        z, p, d = evaluate(test, train, tag)
        out.extend(z)
        paths.extend(p)
        sol[tag] = d
        for policy in ["Instructor", "BestFixed", "Conditional", "WorstCase"]:
            rows = [d for d in z if d["policy"] == policy]
            print(
                stem,
                tag,
                policy,
                *(
                    sum(d[k] for d in rows)
                    for k in [
                        "n",
                        "steps",
                        "exact",
                        "failed",
                        "missed",
                        "extra",
                        "premature",
                    ]
                ),
            )
    save(stem + "_diagnosis", out)
    jlog(stem + "_steps", paths)
    dump(stem + "_solutions", sol)


if __name__ == "__main__":
    run(DEV, "dev")
