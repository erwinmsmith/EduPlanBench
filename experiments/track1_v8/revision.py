from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from core import DEV, GOOD, N, dump, eligible, group, jlog, records, sample, save


@lru_cache(None)
def constraints(V):
    # Two different draft behaviors require at least one exercise that separates them.
    return tuple(
        sorted(
            set(
                sum(1 << j for j in range(N) if a[j] != b[j])
                for a, b in combinations(V, 2)
                if a != b
            )
        )
    )


def items(m):
    return [j for j in range(N) if (m >> j) & 1]


def sat(c, m):
    return all(m & w for w in c)


@lru_cache(None)
def opts(c):
    for k in range(N + 1):
        candidates = [sum(1 << j for j in a) for a in combinations(range(N), k)]
        win = tuple(m for m in candidates if sat(c, m))
        if win:
            return win
    raise ValueError(c)


def req(v):
    return constraints(tuple(sorted(set([GOOD] + v))))


def select(v):
    return opts(req(v))[0]


def greedy(c, order):
    mask = 0
    for j in order:
        if any((not w & mask) and w & (1 << j) for w in c):
            mask |= 1 << j
    return mask


def bestfixed(weights):
    # Fixed order bank (can skip any example that adds no distinction); exact shortest total length.
    @lru_cache(None)
    def dp(mask):
        remaining = Counter()
        for c, w in weights.items():
            unresolved = [r for r in c if not r & mask]
            if not unresolved:
                continue
            uu = 0
            for r in unresolved:
                uu |= r
            for j in items(uu):
                remaining[j] += w
        if not remaining:
            return 0, ()
        return min(
            (v + b, (j,) + tail)
            for j, v in remaining.items()
            for b, tail in [dp(mask | 1 << j)]
        )

    b, order = dp(0)
    return order + tuple(i for i in range(N) if i not in order), b


def issue(x, y):
    return {
        k: [j for j, (a, b) in enumerate(zip(x, y)) if a + b == label]
        for k, label in [("fixed", "01"), ("persistent", "00"), ("regressed", "10")]
    }


def first_demonstration(x, y, order):
    return {k: next(j for j in order if j in v) for k, v in issue(x, y).items() if v}


def incompatible(a, b):
    # A common plan must also be of equal minimum length. Separately test disjoint sets of actual examples.
    return not bool(set(a) & set(b))


def conflict(rows, mode):
    # action can be any minimum contrast worksheet. Upper bound grants full test distribution.
    g = defaultdict(list)
    for r in rows:
        info = {
            "case": [
                (z["raw"], z["behavior"], z["feedback"], z["arm"])
                for z in r["hist"][-mode:]
            ]
        }
        if len(info["case"]) != mode:
            continue
        g[r["fn"], tuple(info["case"])].append(r)
    failures = pairs = diff = 0
    examples = []
    for key, sub in g.items():
        if len(sub) < 2:
            continue
        count = Counter(m for x in sub for m in x["best"])
        failures += len(sub) - max(count.values())
        for p, q in combinations(sub, 2):
            if p["id"] == q["id"]:
                continue
            pairs += 1
            if incompatible(p["best"], q["best"]):
                diff += 1
                if len(examples) < 12:
                    examples.append(
                        [p["id"], q["id"], key[0], p["i"], q["i"], p["best"], q["best"]]
                    )
    return dict(
        window=mode,
        n=sum(len(s) for s in g.values()),
        repeats=sum(len(s) > 1 for s in g.values()),
        pairs=pairs,
        conflict=diff,
        unavoidable=failures,
        examples=examples,
    )


def study(labs, side, stem):
    students = [x for x in records if x["lab"] in labs and sample(x) == side]
    traces = []
    flow = []
    for (pid, l, k), seq in group(students).items():
        hist = []
        for t in seq:
            if not eligible(t):
                continue
            v = t["behavior"]
            changed = not hist or t["code"] != hist[-1]["code"]
            prior = hist[-1] if hist else None
            if prior and t["i"] == prior["i"] + 1:
                x = prior["behavior"]
                cat = issue(x, v)
                act = first_demonstration(x, v, range(N))
                flow.append(
                    dict(
                        id=pid,
                        lab=l,
                        fn=k,
                        i=t["i"],
                        feedback=bool(prior["feedback"]),
                        arm=prior["arm"],
                        revised=changed,
                        earlier_fail=x != GOOD,
                        had_repair=bool(cat["fixed"]),
                        persistent=bool(cat["persistent"]),
                        regression=bool(cat["regressed"]),
                        pass_now=v == GOOD,
                        types=len(act),
                        selection=act,
                    )
                )
            hist.append(t)
            if prior is None or not changed:
                continue
            allv = [h["behavior"] for h in hist]
            c = req(allv)
            best = opts(c)
            tr = dict(
                id=pid, fn=k, lab=l, i=t["i"], hist=list(hist), best=best, obligations=c
            )
            traces.append(tr)
    # Evaluate every new assessable revision. Each row is an updated portfolio, not an independent participant.
    a = []
    orders = {}
    agg = []
    for fn in sorted({t["fn"] for t in traces}):
        sub = [t for t in traces if t["fn"] == fn]
        order, best = bestfixed(Counter(r["obligations"] for r in sub))
        orders[fn] = order
        for tr in sub:
            v = [h["behavior"] for h in tr["hist"]]
            c = tr["obligations"]
            out = dict(
                id=tr["id"],
                lab=tr["lab"],
                fn=fn,
                i=tr["i"],
                length=len(v),
                old_needed=int(not any(sat(c, m) for m in opts(req(v[-2:])))),
                current_needed=int(not any(sat(c, m) for m in opts(req(v[-1:])))),
                different=len(set(v)),
                nobligations=len(c),
            )
            for name, m in [
                ("current", select(v[-1:])),
                ("last2", select(v[-2:])),
                ("instructor", greedy(c, range(N))),
                ("fixed", greedy(c, order)),
                ("optimal", tr["best"][0]),
            ]:
                out[name + "_ok"] = int(sat(c, m))
                out[name + "_size"] = m.bit_count()
                out[name + "_examples"] = ",".join(str(j + 1) for j in items(m))
            a.append(out)
        assert sum(r["fixed_size"] for r in a if r["fn"] == fn) == best
    save(stem + "_worksheets", a)
    jlog(stem + "_transitions", flow)
    dump(stem + "_orders", orders)
    print(
        stem,
        "transitions",
        len(flow),
        "worksheets",
        len(a),
        "persons",
        len(set(t["id"] for t in a)),
    )
    for scope, seq in [
        ("all", a),
        ("3+", [r for r in a if r["length"] >= 3]),
        ("4+", [r for r in a if r["length"] >= 4]),
    ]:
        r = dict(
            scope=scope,
            n=len(seq),
            **{
                k: sum(i[k] for i in seq)
                for k in a[0]
                if k.endswith(("_ok", "_size", "needed"))
            },
        )
        print(r)
        agg.append(r)
    save(stem + "_rubric", agg)
    w = [conflict(traces, i) for i in [1, 2, 3]]
    dump(stem + "_witnesses", w)
    for r in w:
        print({k: v for k, v in r.items() if k != "examples"})
    for seq in [
        flow,
        [x for x in flow if x["feedback"]],
        [x for x in flow if x["feedback"] and x["revised"]],
    ]:
        print(
            len(seq),
            [
                sum(x[k] for x in seq)
                for k in [
                    "earlier_fail",
                    "had_repair",
                    "persistent",
                    "regression",
                    "pass_now",
                ]
            ],
        )
    return traces


if __name__ == "__main__":
    study(DEV, 0, "dev")
