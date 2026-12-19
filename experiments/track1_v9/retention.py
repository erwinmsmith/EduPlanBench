"""Personal archive, class-wide index, and retrieval controls on identical cases."""

from collections import defaultdict
from itertools import product

from core import group, save
from exact import exact
from study import load, write
from workshop import Workshop, collections, pattern


def plan(pairs):
    model = Workshop(pairs)
    model.solve(model.root)
    return model


def labels(x):
    return x["behavior"]


def personal():
    events, days, latest, checks = load()
    end = {u: max(x["t"] for x in v) for (u,), v in group(events, ("id",)).items()}
    data = collections(events)
    out = []
    paths = []
    for k, arr in sorted(data.items()):
        classes = plan([pattern(labels(a), labels(b)) for a, b in arr])
        anonymous = plan(sorted(set(classes.bank)))
        users = defaultdict(list)
        for a, b in arr:
            users[a["id"]].append((a, b))
        for u, seq in users.items():
            seq.sort(key=lambda t: t[0]["t"])
            pairs = [pattern(labels(a), labels(b)) for a, b in seq]
            linked = plan(pairs)
            compressed = plan(sorted(set(pairs)))
            # Forgetting which version followed which is a real information loss.
            # The cross product is a conservative uncertainty set, never evaluated
            # as additional students or observed revisions.
            unlinked = plan(
                [
                    pattern(x, y)
                    for x, y in product(
                        sorted({labels(a) for a, b in seq}),
                        sorted({labels(b) for a, b in seq}),
                    )
                ]
            )
            best, cost, order, picked = exact(linked)
            # Latest pair retained per learner/function. The true collection of
            # possible cases is available without personal labels for omitted work.
            # A teacher knows how many revisions exist. In the single-pair case
            # even a last-pair cache retains the entire local bank.
            last = linked if len(seq) == 1 else classes
            for i, ((a, b), p) in enumerate(zip(seq, pairs)):
                archive_delay = (days[end[u]] - days[b["t"]]).days
                logs = dict(
                    class_only=classes.trace(p),
                    class_unique=anonymous.trace(p),
                    personal=linked.trace(p),
                    unique_notes=compressed.trace(p),
                    unlinked=unlinked.trace(p),
                    last_plus_class=last.trace(p),
                    personal_fixed=linked.trace(p, order, picked),
                )
                info = dict(
                    id=u,
                    fn=k,
                    lab=a["lab"],
                    i=a["i"],
                    n=len(seq),
                    patterns=len(linked.bank),
                    last_lab=int(latest[u] == a["lab"]),
                    days_until_handover=archive_delay,
                    covered_by_last=int(p == pairs[-1]),
                    on_demand_rows=len(seq) - 1 if i == 0 else 0,
                    prior_across_days=int(days[a["t"]] != days[b["t"]]),
                )
                out.append(dict(**info, **{tag: len(v) for tag, v in logs.items()}))
                paths.append(dict(**info, paths=logs))
            assert sum(len(linked.trace(p)) for p in pairs) == best
            assert sum(len(linked.trace(p, order, picked)) for p in pairs) == cost
    save("retention", out)
    write("retention_paths", paths)
    totals = []
    for label, records in [
        ("all", out),
        ("multiple", [x for x in out if x["n"] > 1]),
        ("older_lab", [x for x in out if not x["last_lab"]]),
    ]:
        for key in logs:
            d = defaultdict(int)
            for x in records:
                d[x["id"]] += x[key] - x["personal"]
            totals.append(
                dict(
                    scope=label,
                    policy=key,
                    students=len(d),
                    n=len(records),
                    examples=sum(x[key] for x in records),
                    shorter=sum(n < 0 for n in d.values()),
                    equal=sum(n == 0 for n in d.values()),
                    longer=sum(n > 0 for n in d.values()),
                )
            )
    save("retention_summary", totals)


if __name__ == "__main__":
    personal()
