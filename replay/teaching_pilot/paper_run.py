"""Collect complete, paired pilot or production episodes. Restart from the ledger."""

import argparse
import gzip
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .paper_api import Ledger
from .paper_bank import agenda, dataset, shorten
from .workshop_actor import dump

CONTROLLERS = (
    "Agenda",
    "Rotate",
    "Retry",
    "Repair",
    "Focus",
    "Horizon",
    "Live",
    "Recent",
    "Switch",
)


RULES = {
    1: ("fixed", "schedule", "local", "shared"),
    2: ("order", "final", "plan", "reserve"),
    3: ("scheduled", "greedy", "preplan", "online"),
}


def run(args):
    os.umask(0o077)
    args.out.mkdir(exist_ok=True, parents=True)
    api = Ledger(
        args.ledger, sys.stdin.readline().strip() if args.calls else "", args.calls
    )
    for quarter in args.quarters:
        for track in args.tracks:
            rows = dataset(args.bank, track)[: args.limit]

            def execute(i, track=track, rows=rows, quarter=quarter):
                data = shorten(track, rows[i], quarter)
                if args.rules:
                    from .paper_bank import review, term

                    width = (
                        len(review(data).initial)
                        if track == 1
                        else len(data.cases)
                        if track == 2
                        else len(term(data).queues)
                    )
                    order, key, quality = list(range(width)), None, "rule"
                else:
                    order, key, quality = agenda(track, data, api, quarter)
                entry = {
                    "track": track,
                    "id": i + 1,
                    "agenda": order,
                    "receipt": key,
                    "quality": quality,
                }
                if not args.prepare:
                    if track == 1:
                        from .paper_review import episodes
                    elif track == 2:
                        from .paper_tutorial import episodes
                    else:
                        from .paper_course import episodes
                    choices = RULES[track] if args.rules else CONTROLLERS
                    logs = (
                        episodes(data, order, api, choices, quarter)
                        if track == 2
                        else episodes(data, order, api, choices)
                    )
                    entry["runs"] = logs
                return entry

            dest = args.out if quarter == 4 else args.out / f"Q{quarter}"
            folder = dest / ("agenda" if args.prepare else "full") / f"T{track}"
            folder.mkdir(exist_ok=True, parents=True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                indices = list(range(len(rows)))
                if track == 3:
                    # Start the longest calendars first. Output keys stay in roster order.
                    indices.sort(
                        key=lambda i: (
                            -len({d for p in rows[i][0]["parts"] for d in p["dates"]})
                        )
                    )
                jobs = [pool.submit(execute, i) for i in indices]
                try:
                    for n, job in enumerate(as_completed(jobs), 1):
                        entry = job.result()
                        path = folder / f"{entry['id']:04d}.json.gz"
                        temp = path.with_suffix(".tmp")
                        with gzip.open(temp, "wt", compresslevel=3) as f:
                            print(dump(entry), file=f)
                        temp.replace(path)
                        if n % 10 == 0 or n == len(rows):
                            print(
                                quarter, track, n, len(rows), len(api.data), flush=True
                            )
                except BaseException:
                    for job in jobs:
                        job.cancel()
                    raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bank", "out", "ledger"):
        p.add_argument(k, type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--tracks", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3]
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--calls", type=int, default=0)
    p.add_argument("--quarters", type=int, nargs="+", choices=(1, 2, 3, 4), default=[4])
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--rules", action="store_true")
    args = p.parse_args()
    if args.calls < 0 or args.workers < 1 or args.limit is not None and args.limit < 1:
        p.error("Bad limits")
    run(args)
