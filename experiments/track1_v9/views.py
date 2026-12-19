"""Optimal policies with shared visible evidence in the contrast classroom."""

from collections import defaultdict
from itertools import product

from core import save
from paired_lab import combined, pair, source


def run():
    scores = []
    summary = []
    for k, fold, learners, peers, finals, end in source():
        views = defaultdict(lambda: defaultdict(list))
        for u, steps in learners.items():
            f = finals[u]
            p = tuple(x[2] for x in steps)
            public = (f["behavior"], len(steps))
            visible = {
                "anonymous": (),
                "current_grade": public,
                "current_code": (public, f["raw"]),
                "last_pair": (public, p[-1]),
                "last_pair_code": (
                    public,
                    p[-1],
                    tuple(x["raw"] for x in steps[-1][:2]),
                ),
                "first_last": (public, p[0], p[-1]),
                "last_lab": (public, p if f["lab"] == end[u] else ()),
                "notes": tuple(sorted(p)),
                "personal": u,
            }
            for tag, key in visible.items():
                views[tag][key].extend((u, case) for case in p)
        others = [x[2] for x in peers]
        cache = {}
        for name, buckets in views.items():
            total = ambiguous = count = 0
            by_user = defaultdict(int)
            for members in buckets.values():
                count += len(members) * len(others)
                if len(set(u for u, p in members)) > 1:
                    ambiguous += len(members) * len(others)
                key = tuple(sorted(p for u, p in members))
                if key not in cache:
                    t = combined(key, others)
                    optimum = t.solve(t.root)
                    lengths = {p: len(t.trace(p)) for p in t.bank}
                    cache[key] = optimum, lengths
                opt, lengths = cache[key]
                total += opt
                for (u, p), q in product(members, others):
                    by_user[u] += lengths[pair(p, q)]
            assert total == sum(by_user.values())
            scores.extend(
                dict(fn=k, fold=fold, view=name, id=u, checks=n)
                for u, n in by_user.items()
            )
            summary.append(
                dict(
                    fn=k, fold=fold, view=name, n=count, shared=ambiguous, checks=total
                )
            )
        print(k, fold, "done", flush=True)
    save("paired_views", summary)
    save("paired_students", scores)
    save(
        "view_summary",
        [
            dict(
                view=name,
                **{
                    f: sum(r[f] for r in summary if r["view"] == name)
                    for f in ("n", "shared", "checks")
                },
            )
            for name in views
        ],
    )


if __name__ == "__main__":
    run()
