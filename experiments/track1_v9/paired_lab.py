"""Contrast a personal revision and an independent class revision on a shared input."""

from collections import defaultdict
from itertools import product
from time import monotonic

from core import group, sample, save
from ordering import search as exact
from study import load, write
from workshop import Workshop, collections, pattern


def pair(p, q):
    return tuple(x + y for x, y in zip(p, q))


def source():
    events, days, end, _ = load()
    for fn, arr in sorted(collections(events).items()):
        for fold in (0, 1):
            personal = defaultdict(list)
            peers = []
            finals = {
                u: v[-1] for (u, k), v in group(events, ("id", "fn")).items() if k == fn
            }
            for a, b in arr:
                case = pattern(a["behavior"], b["behavior"])
                if sample(a) == fold:
                    personal[a["id"]].append((a, b, case))
                else:
                    peers.append((a, b, case))
            for v in personal.values():
                v.sort(key=lambda e: e[0]["t"])
            assert (
                peers
                and personal
                and not set(personal) & {x["id"] for x, y, p in peers}
            )
            yield fn, fold, personal, peers, finals, end


def combined(personal, peers):
    return Workshop([pair(p, q) for p in personal for q in peers])


def run():
    rows = []
    logs = []
    proofs = []
    time = monotonic()
    for k, fold, users, peers, finals, end in source():
        others = [e[2] for e in peers]
        known = {}
        for u, seq in users.items():
            cases = tuple(e[2] for e in seq)
            sig = tuple(sorted(cases))
            if sig not in known:
                t = combined(cases, others)
                best, cost, order, pick = exact(t)
                known[sig] = (
                    best,
                    cost,
                    order,
                    {p: (t.trace(p), t.trace(p, order, pick)) for p in t.bank},
                )
            best, cost, order, table = known[sig]
            total = len(cases) * len(others)
            row = dict(
                id=u,
                fn=k,
                fold=fold,
                n=total,
                personal=len(cases),
                patterns=len(set(cases)),
                earlier_lab=int(seq[0][0]["lab"] != end[u]),
                dynamic=best,
                fixed=cost,
                gap=cost - best,
            )
            rows.append(row)
            proofs.append(dict(**row, order=order))
            for (a, b, p), (x, y, q) in product(seq, peers):
                dy, fx = table[pair(p, q)]
                logs.append(
                    dict(
                        id=u,
                        fn=k,
                        i=a["i"],
                        peer=x["id"],
                        other=x["i"],
                        dynamic=dy,
                        fixed=fx,
                    )
                )
        print(
            k,
            fold,
            len(users),
            len(others),
            len(rows),
            len(logs),
            round(monotonic() - time, 2),
            flush=True,
        )
    save("paired_lab", rows)
    write("paired_lab_paths", logs)
    write("paired_lab_orders", proofs)


if __name__ == "__main__":
    run()
