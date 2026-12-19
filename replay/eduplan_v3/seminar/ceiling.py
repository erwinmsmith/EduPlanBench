"""Post hoc finite-paper bounds. No planner in audit.py may import these papers."""

import argparse
from collections import defaultdict
from pathlib import Path

from ..curriculum.audit import csv_file
from ..derivation.core import Graph
from ..derivation.plan import Planner
from ..portfolio.source import load
from ..rounds.audit import gather
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from .core import agendas, project
from .source import PANELS, REPLICA


def bounds(req, past, papers):
    """Same public request and same relevant prior marks, with multiplicities."""
    plan = Planner(Graph(req, past), papers=papers)
    try:
        if len(set(papers)) == 1:
            # All executions traverse the same branch. The optimal realized
            # order is itself a valid fixed and hence FIFO policy.
            best = plan.solve(plan.start, "adaptive")[0]
            v = {
                "adaptive": best,
                "defer": best,
                "fixed": best,
                "myopic": plan.solve(plan.start, "myopic")[0],
            }
        else:
            v = plan.optima()
        return {
            "adaptive": v["adaptive"],
            "defer": v["defer"],
            "myopic": v["myopic"],
            "fixed": v["fixed"],
            "gap": v["adaptive"] - v["defer"],
            "joint": int(v["adaptive"] > max(v["myopic"], v["defer"])),
        }
    finally:
        plan.release()


def report(transfer, old, new, output, *, replication=False):
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    positions = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(old, "placements").items()
    }
    units = tuple(agendas(lib, labels))
    menus = defaultdict(list)
    for k in REPLICA if replication else PANELS:
        for r in gather(new, lib, labels, positions, k, "streams")[0]:
            for u in units:
                t = project(r, u)
                if t:
                    menus[t.request, tuple(sorted(t.old))].append(t.marks)
    rows = []
    for (req, past), papers in menus.items():
        rows.append(
            {
                "module": req.module.name,
                "cases": " ".join(map(str, req.cases)),
                "past": " ".join(f"{i}={y}" for i, y in past),
                "episodes": len(papers),
                "patterns": len(set(papers)),
                **bounds(req, past, papers),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_file(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("transfer", "old", "new", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replication", action="store_true")
    report(**vars(parser.parse_args()))
