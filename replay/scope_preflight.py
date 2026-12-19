"""Non-search controller screen on separate students, one per group and agenda."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eduplan_v3.clinic.flash import PANEL, REPAIR, C, Provider, episode, guide, read


def select(tasks, excluded):
    seen = {t.owner for t in tasks[:excluded]}
    groups = sorted({t.owner[0] for t in tasks})
    agendas = sorted({t.request.module.name for t in tasks})
    for group in groups:
        for agenda in agendas:
            i = next(
                i
                for i, t in enumerate(tasks)
                if t.owner[0] == group
                and t.request.module.name == agenda
                and t.owner not in seen
            )
            seen.add(tasks[i].owner)
            yield i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--live", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    os.umask(0o077)
    _, tasks, labels, books, weights = read(args.bank / (PANEL + ".gz"), PANEL)
    cases = list(select(tasks, 10))
    print("Students", len(cases), flush=True)
    spec = guide()
    args.folder.mkdir(exist_ok=True)
    if args.live:
        print("Waiting for key on stdin", flush=True)
        key = sys.stdin.readline().strip()
        if not key:
            raise ValueError("Empty key")
    else:
        key = None
    provider = Provider(args.folder, key)
    methods = [m for m in C["controllers"] if m not in ("ToT", "LATS")]

    def run(job):
        i, v, m = job
        t = tasks[i]
        g = t.request.module.course
        result = episode(
            t,
            (books[g], labels[g], spec),
            weights(t.request)[0],
            m,
            v,
            C["seed"] + i,
            provider,
        )
        return dict(index=i, **result)

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(
            pool.map(run, [(i, v, m) for i in cases for v in REPAIR for m in methods])
        )
    filename = args.folder / "screen.json"
    if args.live:
        filename.write_text(json.dumps(rows, ensure_ascii=False))
    elif json.loads(filename.read_text()) != json.loads(json.dumps(rows)):
        raise RuntimeError("Screen replay mismatch")
    for v in REPAIR:
        print(
            v,
            {
                m: sum(r["gsr"] for r in rows if r["method"] == m and r["view"] == v)
                for m in methods
            },
        )
    print("Failures", sum(bool(r["error"]) for r in rows))
    provider.report()


if __name__ == "__main__":
    main()
