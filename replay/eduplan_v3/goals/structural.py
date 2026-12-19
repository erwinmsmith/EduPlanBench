"""Optional post-hoc test on actual support. No output goes to the deployment policies."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from ..curriculum.audit import csv_file
from ..portfolio.source import load
from ..rounds.audit import gather
from ..seminar.core import agendas, project
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from .solver import compile_solver, problem, retrospective
from .source import GROUPS


def bounds(exe, group):
    (req, old), tasks = group
    n = len(req.cases)
    masks = tuple(sum(1 << i for i, y in enumerate(t.marks) if not y) for t in tasks)
    p = problem(req, old, ((1, 1),) * n, "direct")
    policy = retrospective(p, masks, exe)
    offset = (n + 1) * sum(p.ready((1 << n) - 1, e) for e in masks)
    values = {k: offset - v for k, v in policy.values.items()}
    return dict(
        agenda=req.module.name,
        cases=" ".join(map(str, req.cases)),
        history=" ".join(f"{i}={v}" for i, v in old),
        tasks=len(tasks),
        distinct=len(set(masks)),
        **values,
        gap=values["defer"] - values["adaptive"],
    )


def audit(transfer, old, new, report, jobs=1):
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    pos = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(old, "placements").items()
    }
    units = list(agendas(lib, labels))
    groups = defaultdict(list)
    for k in GROUPS:
        for r in gather(new, lib, labels, pos, k, "streams")[0]:
            for unit in units:
                if (t := project(r, unit)) is not None:
                    groups[t.request, tuple(sorted(t.old))].append(t)
    with TemporaryDirectory() as d:
        exe = compile_solver(d)
        with ThreadPoolExecutor(jobs) as pool:
            results = list(pool.map(lambda x: bounds(exe, x), groups.items()))
    csv_file(report, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("transfer", "old", "new", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    audit(**vars(parser.parse_args()))
