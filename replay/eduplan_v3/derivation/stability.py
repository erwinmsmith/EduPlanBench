"""Exploratory deletion of each reference group in the matched linked seminar."""

import argparse
from pathlib import Path

from ..curriculum.audit import csv_file
from ..portfolio.source import load
from ..rounds.audit import gather
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from .casebook import library, pattern, roots, shared_suffix
from .core import Graph, modules, task
from .linked import joined
from .plan import Planner
from .source import earlier


def check(pool, source):
    """Keep both histories fixed. Re-solve the archive after removing a group."""
    a, b = source
    rows = {}
    for cases in ("common", "personal"):
        for prior in (a, b):
            target = tuple(sorted(prior.old))
            papers = [
                t.marks
                for t in pool
                if cases == "common" or tuple(sorted(t.old)) == target
            ]
            if not papers:
                continue
            p = Planner(Graph(prior.request, target), papers=papers)
            live = p.solve(p.start, "adaptive")[0]
            immediate = p.solve(p.start, "myopic")[0]
            defer = p.priority()[0]
            rows[cases, pattern(target)] = {
                "papers": len(papers),
                "adaptive": live,
                "myopic": immediate,
                "defer": defer,
                "roots": roots(p),
                "strict": int(live > max(immediate, defer)),
            }
            p.release()
    for (cases, key), stats in rows.items():
        other = [v for (k, u), v in rows.items() if k == cases and key != u]
        gap = bool(other and set(stats["roots"]).isdisjoint(other[0]["roots"]))
        yield {"source": cases, "pattern": key, **stats, "disjoint": int(gap)}


def run(transfer, folder, out):
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    positions = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(folder, "placements").items()
    }
    units = joined(modules(lib, labels))
    (m,) = [m for m in units if m.past == (5, 14)]
    pool = library(
        [
            t
            for k in earlier()
            for r in gather(folder, lib, labels, positions, k, "streams")[0]
            if (t := task(r, m))
        ]
    )
    a, b = max(
        (
            (a, b)
            for a in pool
            for b in pool
            if pattern(sorted(a.old)) == "01" and pattern(sorted(b.old)) == "11"
        ),
        key=lambda pair: shared_suffix(*pair),
    )
    if not shared_suffix(a, b):
        raise ValueError("Missing matched histories")
    table = []
    for k in earlier():
        kept = [t for t in pool if t.owner[0] != k]
        for row in check(kept, (a, b)):
            table.append({"omitted": k, "removed": len(pool) - len(kept), **row})
    csv_file(out, table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("transfer", "folder", "out"):
        p.add_argument(arg, type=Path)
    opts = p.parse_args()
    run(opts.transfer, opts.folder, opts.out)
