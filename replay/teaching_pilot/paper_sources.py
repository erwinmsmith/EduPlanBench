"""Freeze private inputs for the three-track planning study. No student ids in exports."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from construct_audit.signals import sha

from . import transfer_cycle as tc
from .course_kt import calendar
from .course_practice import Term
from .joint_kt import prefix
from .practice_class import kernels, modules
from .practice_fit import fit
from .preparation import calibration


def primitive(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def write(path, stream):
    with gzip.open(path, "wt", encoding="utf8") as f:
        for row in stream:
            print(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    default=primitive,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                file=f,
            )


def terms(cache, production, raw, fit_file, out):
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit_file
    )
    params = frozen["both"]
    learned = fit(db, items, model, index, pairs, params)
    (out / "transitions.json").write_text(
        json.dumps(learned, indent=2, default=primitive)
    )
    kernel = kernels(learned)
    for cohort, roster in samples.items():
        slots = goals = 0
        for n, uid in enumerate(roster, 1):
            s = db[uid]
            if len({q for _, q, *_ in s}) != len(s):
                raise ValueError("Repeated exercise")
            base = calendar(s, items, model, index, pairs, pool, bank, solo, params)
            t = Term(
                modules(
                    s,
                    base,
                    items,
                    model,
                    index,
                    pairs,
                    pool,
                    bank,
                    params,
                    prefix(s, model, items)[1],
                ),
                kernel,
            )
            slots += len(t.dates)
            goals += t.goals
            yield {
                "sample": cohort,
                "number": n,
                "seed": int(sha("term|" + uid)[:16], 16),
                "parts": [asdict(p) for p in t.parts],
            }
        print(cohort, len(roster), slots, goals, flush=True)


def courses(base, old, sources):
    lib, lookup = tc.integrate(tc.load(base, "catalog"))
    tags = tc.rubric(lookup)
    specs = json.loads(Path(tc.__file__).with_name("transfer_goals.json").read_text())
    units = list(tc.agendas(lib, tags))
    positions = {
        g: {int(s): dict(v) for s, v in rows.items()}
        for g, rows in tc.load(old, "placements").items()
    }
    counts = defaultdict(Counter)
    for group in tc.manifest(linked=True):
        for rec in tc.gather(old, lib, tags, positions, group, "streams")[0]:
            counts[rec.course].update((i + 1, y) for i, y in rec.marks().items())
    rates = {
        g: {i: ct[i, 1] / (ct[i, 1] + ct[i, 0]) for i, y in ct}
        for g, ct in counts.items()
    }
    students = {}
    for panel, folder in sources.items():
        for group in tc.PANELS[panel]:
            for rec in tc.gather(folder, lib, tags, positions, group, "streams")[0]:
                if not any(tc.project(rec, u) is not None for u in units):
                    continue
                g = rec.course
                book = lib[g]
                spec = specs[book.name]
                ids = {i for _, _, src, dst in spec for i in src + dst}
                history = tuple(
                    tuple((i + 1, int(y)) for i, y in b.marks if i + 1 in ids)
                    for b in rec.stream
                )
                owner = students.setdefault((panel, rec.owner), len(students) + 1)
                roots = {
                    i for u in units if u.lesson.course == g for i in u.lesson.past
                }
                c = tc.calendar(book, spec, history, roots, rates[g])
                yield {
                    "sample": panel,
                    "owner": owner,
                    "course": book.name,
                    "history": history,
                    "rank": list(book.rank),
                    "text": list(book.text),
                    "rate": sorted(rates[g].items()),
                    "roots": sorted(roots),
                    "capacity": tc.ceiling(c, history),
                }
        print(panel, len(students), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--kt", nargs=4, type=Path)
    parser.add_argument("--review", nargs="+")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.kt:
        write(args.out / "courses.jsonl.gz", terms(*args.kt, args.out))
    if args.review:
        base, old, *folders = args.review
        sources = {k: Path(p) for k, p in (s.split("=", 1) for s in folders)}
        write(args.out / "reviews.jsonl.gz", courses(Path(base), Path(old), sources))


if __name__ == "__main__":
    main()
