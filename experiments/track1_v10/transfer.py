"""Use the current assessment as a cutoff and score only never-seen questions in the next one."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from features import VIEWS, batches, read, section
from pilot import predict, save
from scipy.stats import binomtest


def run(name):
    fit = json.loads(Path("fitted.json").read_text())
    data = read(name)
    allrows = []
    for u, arr in data.items():
        blocks = batches(arr)
        exams = [v for v in blocks if not v[0].mode]
        complete = sorted(blocks, key=lambda a: a[-1].t)
        h = 0
        last = None
        rolling = defaultdict(Counter)
        recent = defaultdict(Counter)
        latest = {}
        retained = defaultdict(Counter)
        for old, new in zip(exams, exams[1:]):
            end = old[-1].t
            if new[0].t <= end:
                continue
            while h < len(complete) and complete[h][-1].t <= end:
                z = complete[h]
                h += 1
                if last != z[-1].t:
                    recent.clear()
                last = z[-1].t
                for x in z:
                    for k in ["all", section(x.item)]:
                        rolling[k][x.correct] += 1
                        recent[k][x.correct] += 1
                    if x.item not in latest or x.t > latest[x.item].t:
                        latest[x.item] = x
            retained.clear()
            for x in latest.values():
                for k in ["all", section(x.item)]:
                    retained[k][x.correct] += 1
            # Items appearing between preparation and the next assessment
            # cannot count as new transfer. This mask is evaluation-only.
            already = {x.item for x in arr if x.t < new[0].t}
            old_topics = {section(x.item) for x in old}

            def summary(d, k):
                count = sum(d[k].values())
                return [d[k][1] / count if count else 0, int(count > 0)]

            def span(d, sec):
                return summary(d, "all") + summary(d, sec)

            targets = []
            for x in new:
                q = x.item
                sec = section(q)
                if q in already or sec not in old_topics:
                    continue
                vec = (
                    [1, fit["prior"]["items"].get(q, fit["prior"]["overall"])]
                    + [0] * 4
                    + span(recent, sec)
                    + [0] * 4
                    + span(retained, sec)
                    + [0] * 2
                    + span(rolling, sec)
                    + [0] * 6
                )
                est = predict(fit["models"], vec)
                targets.append((q, x.correct, est))
            if not targets:
                continue
            targets.sort(key=lambda z: z[0])
            Y = tuple(t[1] for t in targets)
            for method in VIEWS:
                p = [t[2][method] for t in targets]
                ranking = sorted(range(len(Y)), key=lambda j: p[j])
                errors = sum(1 - z for z in Y)
                effort = sum(i + 1 for i, j in enumerate(ranking) if not Y[j])
                cost = sum((b - a) ** 2 for a, b in zip(p, Y))
                allrows.append(
                    dict(
                        user=u,
                        session=old[0].test,
                        method=method,
                        items=len(Y),
                        errors=errors,
                        positions=effort,
                        squared=cost,
                    )
                )
    save(name + "_transfer", allrows)
    totals = []
    for metric in ["positions", "squared"]:
        group = defaultdict(Counter)
        for row in allrows:
            group[row["method"]][row["user"]] += row[metric]
        for method, items in group.items():
            v = [x - group["history"][u] for u, x in items.items()]
            w = sum(x > 0 for x in v)
            l = sum(x < 0 for x in v)
            totals.append(
                dict(
                    metric=metric,
                    method=method,
                    users=len(items),
                    items=sum(r["items"] for r in allrows if r["method"] == method),
                    errors=sum(r["errors"] for r in allrows if r["method"] == method),
                    value=sum(items.values()),
                    wins=w,
                    ties=len(items) - w - l,
                    losses=l,
                    sign=binomtest(w, w + l).pvalue if w + l else 1,
                )
            )
    save(name + "_prospective", totals)


if __name__ == "__main__":
    for k in ["feb", "mar"]:
        run(k)
