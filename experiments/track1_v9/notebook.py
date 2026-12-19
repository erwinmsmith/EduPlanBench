"""Replay end-of-term retrieval, including strong fixed and short-record policies."""

from collections import Counter, defaultdict
from itertools import product

from core import save
from paired_lab import combined, pair, source
from study import load


def run():
    events, days, _, _ = load()
    stream = defaultdict(list)
    for r in events:
        stream[r["id"]].append(r["t"])
    scores = []
    for k, fold, users, peers, _, end in source():
        class_cases = [x[2] for x in peers]
        # These archives are anonymous. They retain all classroom examples
        # except the ones already stored in the visible position(s).
        older = [e[2] for seq in users.values() for e in seq[:-1]]
        middle = [e[2] for seq in users.values() for e in seq[1:-1]]
        cache = {}
        for u, seq in users.items():
            cases = [e[2] for e in seq]
            # Streaming and on-demand retrieval produce the same minimal
            # sufficient statistic for this finite case bank.
            notebook = Counter()
            for p in cases:
                notebook[p] += 1
            archive = list(cases[-1:])
            reads = 0
            for e in seq[:-1]:
                archive.append(e[2])
                reads += 1
            assert notebook == Counter(archive)
            options = {
                "last": cases[-1:] + (older if len(cases) > 1 else []),
                "first_last": (
                    [cases[0], cases[-1]] + middle if len(cases) > 2 else cases
                ),
                "latest_lab": (
                    cases
                    if seq[0][0]["lab"] == end[u]
                    else [
                        z[2]
                        for v in users.values()
                        if v[0][0]["lab"] != end[v[0][0]["id"]]
                        for z in v
                    ]
                ),
                "notebook": list(notebook.elements()),
                "on_demand": archive,
            }
            row = dict(
                id=u,
                fn=k,
                n=len(cases) * len(peers),
                retrieved=reads,
                oldest_days=(days[max(stream[u])] - days[seq[0][1]["t"]]).days,
                newest_days=(days[max(stream[u])] - days[seq[-1][1]["t"]]).days,
            )
            for view, known in options.items():
                key = tuple(sorted(known))
                if key not in cache:
                    t = combined(key, class_cases)
                    t.solve(t.root)
                    cache[key] = {p: len(t.trace(p)) for p in t.bank}
                row[view] = sum(
                    cache[key][pair(p, q)] for p, q in product(cases, class_cases)
                )
            assert row["notebook"] == row["on_demand"]
            scores.append(row)
        print(k, fold, len(scores), flush=True)
    save("notebooks", scores)
    summary = []
    for view in options:
        diff = defaultdict(int)
        for x in scores:
            diff[x["id"]] += x[view] - x["notebook"]
        summary.append(
            dict(
                view=view,
                n=sum(r["n"] for r in scores),
                checks=sum(x[view] for x in scores),
                students=len(diff),
                shorter=sum(v < 0 for v in diff.values()),
                same=sum(v == 0 for v in diff.values()),
                longer=sum(v > 0 for v in diff.values()),
                retrieved=sum(x["retrieved"] for x in scores)
                if view == "on_demand"
                else 0,
            )
        )
    save("notebook_summary", summary)


if __name__ == "__main__":
    run()
