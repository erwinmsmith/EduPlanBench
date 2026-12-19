"""Recompute all three panels, sharing only policies for identical public inputs."""

import argparse
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from ..derivation.audit import frequencies
from ..derivation.core import Graph
from ..derivation.source import manifest
from ..portfolio.source import load
from ..rounds.audit import fit, gather
from ..seminar.core import agendas, project
from ..seminar.solver import encode, estimate
from ..seminar.source import PANELS, REPLICA
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from .audit import audit
from .solver import compile_tools
from .source import GROUPS


def inputs(transfer, old, panels):
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    pos = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(old, "placements").items()
    }
    refs = [
        r
        for k in manifest(linked=True)
        for r in gather(old, lib, labels, pos, k, "streams")[0]
    ]
    prior, training = frequencies(refs), fit(refs)
    units = tuple(agendas(lib, labels))
    for folder, names in panels:
        for k in names:
            for r in gather(folder, lib, labels, pos, k, "streams")[0]:
                for unit in units:
                    t = project(r, unit)
                    if not t:
                        continue
                    req = t.request
                    latest = tuple(
                        (i + 1, y) for i, y in t.history[-1].marks if i + 1 in req.past
                    )
                    w, _ = estimate(req.module.course, req.cases, prior, training)
                    for old_marks, modes in ((t.old, range(5)), (latest, [0])):
                        _, body = encode(Graph(req, old_marks), w).split("\n", 1)
                        for mode in modes:
                            yield f"{len(req.cases)} {mode}\n" + body


def run(transfer, old, a, b, c, reports, jobs):
    panels = [(a, PANELS), (b, REPLICA), (c, GROUPS)]
    with TemporaryDirectory() as folder:
        cache = Path(folder)
        exe, _ = compile_tools(folder)

        def compile_input(raw):
            out = subprocess.check_output([str(exe)], input=raw, text=True)
            (cache / hashlib.sha256(raw.encode()).hexdigest()).write_text(out)

        unique = sorted(
            set(inputs(transfer, old, panels)), key=lambda x: (-int(x.split()[0]), x)
        )
        with ThreadPoolExecutor(jobs) as pool:
            for _ in pool.map(compile_input, unique):
                pass
        for name, (folder, _) in zip("ABC", panels, strict=True):
            audit(transfer, old, folder, reports / name, panel=name, cache=cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("transfer", "old", "a", "b", "c", "reports"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    run(**vars(parser.parse_args()))
