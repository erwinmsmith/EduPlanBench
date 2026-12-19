"""Use the identical 104 development papers for joined and separate reviews."""

import argparse
from pathlib import Path

from ..curriculum.audit import csv_file
from ..portfolio.source import load
from ..rounds.audit import gather
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from .casebook import library, roots
from .core import Graph, Request, modules, task
from .linked import joined
from .plan import Planner
from .source import earlier


def run(transfer, folder, out):
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    positions = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(folder, "placements").items()
    }
    units = tuple(modules(lib, labels))
    (combined,) = [m for m in joined(units) if m.past == (5, 14)]
    parts = [
        m
        for m in units
        if set(m.cases) <= set(combined.cases) and m.course == combined.course
    ]
    pool = library(
        [
            t
            for k in earlier()
            for r in gather(folder, lib, labels, positions, k, "streams")[0]
            if (t := task(r, combined))
        ]
    )
    results = []
    for m in (*parts, combined):
        indices = [combined.cases.index(i) for i in m.cases]
        papers = [tuple(t.marks[i] for i in indices) for t in pool]
        if m.past != combined.past:
            raise ValueError("Different foundations")
        for mode in ("thread", "all") if m == combined else ("thread",):
            for old in ("01", "11"):
                req = Request(m, m.past, m.cases)
                p = Planner(
                    Graph(req, tuple(zip(m.past, map(int, old), strict=True)), mode),
                    papers=papers,
                )
                results.append(
                    {
                        "module": m.name,
                        "mode": mode,
                        "history": old,
                        "papers": len(pool),
                        "items": len(indices),
                        "roots": roots(p),
                        **p.optima(),
                    }
                )
                p.release()
    csv_file(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("transfer", "folder", "out"):
        parser.add_argument(arg, type=Path)
    opts = parser.parse_args()
    run(opts.transfer, opts.folder, opts.out)
