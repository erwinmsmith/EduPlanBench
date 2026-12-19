"""Information controls for an optimal review using a coarser student record.

Grant each comparator the exact pooled empirical distribution for each visible
record, including evaluation cases. This deliberately optimistic finite-set
bound is not an estimate on new students. A shared policy cannot do better
on that set without additional information or a different action space.
"""

from collections import defaultdict

from core import group, save
from exact import exact
from study import load
from workshop import Workshop, collections, pattern


def main():
    events, days, end_lab, _ = load()
    all_cases = collections(events)
    totals = []
    results = []
    for k, arr in sorted(all_cases.items()):
        learners = defaultdict(list)
        for a, b in arr:
            learners[a["id"]].append((a, b))
        finals = {
            u: v[-1] for (u, f), v in group(events, ("id", "fn")).items() if f == k
        }
        views = defaultdict(lambda: defaultdict(list))
        for u, steps in learners.items():
            steps.sort(key=lambda ab: ab[0]["t"])
            p = [pattern(a["behavior"], b["behavior"]) for a, b in steps]
            n = len(steps)
            last = steps[-1]
            raw = tuple(x["raw"] for x in last)
            f = finals[u]
            public = f["behavior"], n
            features = {
                "class": (),
                "current_grade": public,
                "current_code": (public, f["raw"]),
                "last_pair": (public, p[-1]),
                "last_pair_raw": (public, p[-1], raw),
                "first_last": (public, p[0], p[-1]),
                "last_lab": (public, tuple(p) if end_lab[u] == f["lab"] else ()),
                "bag": (public, tuple(sorted(set(p)))),
                "frequency_notes": tuple(sorted(p)),
                "personal": u,
            }
            for tag, key in features.items():
                views[tag][key].extend(
                    (u, a["i"], case) for (a, b), case in zip(steps, p)
                )
        for tag, buckets in views.items():
            total = fixed = ambiguous = 0
            for group_rows in buckets.values():
                if len({x[0] for x in group_rows}) > 1:
                    ambiguous += len(group_rows)
                t = Workshop([x[2] for x in group_rows])
                best, cost, order, picked = exact(t)
                total += best
                fixed += cost
                for u, i, p in group_rows:
                    results.append(
                        dict(
                            fn=k,
                            id=u,
                            i=i,
                            view=tag,
                            dynamic=len(t.trace(p)),
                            fixed=len(t.trace(p, order, picked)),
                        )
                    )
            totals.append(
                dict(
                    fn=k,
                    view=tag,
                    n=len(arr),
                    shared=ambiguous,
                    dynamic=total,
                    fixed=fixed,
                )
            )
    save("pooled", totals)
    save("pooled_paths", results)
    summary = []
    for tag in views:
        a = [x for x in totals if x["view"] == tag]
        summary.append(
            dict(
                view=tag,
                **{
                    m: sum(x[m] for x in a) for m in ("n", "shared", "dynamic", "fixed")
                },
                conflicts=sum(x["dynamic"] < x["fixed"] for x in a),
            )
        )
    save("pooled_summary", summary)


if __name__ == "__main__":
    main()
