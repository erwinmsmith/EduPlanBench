"""Collect matched Flash decisions on a private host and replay its ledger offline."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from .flash_worker import complete
from .solution_study import material, play, prepare, run, status
from .workshop_actor import Receipts, dump, parse, request


class Sessions:
    """Run independent questions concurrently. One writer for the whole ledger."""

    def __init__(self, path, key, limit):
        self.entries = Receipts(path)
        self.key = key
        self.remaining = limit
        self.guard = Lock()
        self.locks = {}

    def query(self, role, batch):
        if (
            role not in ("solution_group", "clinic_teach", "casebook_teach")
            or len(batch) != 1
        ):
            raise ValueError("Expected one classroom decision")
        job = request(role, batch[0])
        h = job[0]
        with self.guard:
            lock = self.locks.setdefault(h, Lock())
        with lock:
            with self.guard:
                if h in self.entries.cache:
                    return [(h, parse(self.entries.cache[h]["answer"]))]
                if (self.entries.path.parent / "STOP").exists():
                    raise RuntimeError("Paused")
                if not self.key or self.remaining <= 0:
                    raise RuntimeError("Need a credential and remaining calls")
                self.remaining -= 1
            row = complete(self.key, job)
            row["role"] = role
            with self.guard:
                with self.entries.path.open("a", encoding="utf-8") as out:
                    print(dump(row), file=out)
                self.entries.cache[h] = row
            return [(h, parse(row["answer"]))]


def collect(topics, plans, api, paired, workers):
    def lesson(q, t, p):
        result = {}
        for mode in ("flash", "flash_last") if paired else ("flash",):
            r = play(t, p, mode, api)
            result[mode] = r["summary"]["complete"]
        return {"question": q, "students": len(t.cases), **result}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(lesson, q, t, p)
            for q, (t, p) in enumerate(zip(topics, plans, strict=True), 1)
            if status(t) == "ready"
        ]
        try:
            for job in as_completed(jobs):
                print(dump(job.result()), flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "bank", "preparation", "ledger", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--calls", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (
        args.calls < 0
        or args.workers < 1
        or (args.limit is not None and args.limit <= 0)
    ):
        parser.error("Use a nonnegative call limit and positive counts")
    topics = material(args.source, args.bank)[: args.limit]
    plans = prepare(topics, args.preparation, args.curriculum)
    if args.calls:
        api = Sessions(args.ledger, sys.stdin.readline().strip(), args.calls)
        collect(topics, plans, api, args.paired, args.workers)
    result = run(
        topics,
        plans,
        args.out,
        Receipts(args.ledger),
        paired=args.paired,
        guide=args.curriculum,
    )
    print(dump(result), flush=True)


if __name__ == "__main__":
    main()
