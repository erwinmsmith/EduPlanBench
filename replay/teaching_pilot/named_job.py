"""Run the four declared budgets with automatic checkpointing and a paired export."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import subprocess
from .named_run import Store, execute
from .named_policy import NAMES


def mark(path, stage, **kwargs):
    temp = path / "status.tmp"
    temp.write_text(
        json.dumps(dict(stage=stage, updated=int(time.time()), **kwargs), indent=2)
    )
    temp.replace(path / "status.json")
    print(stage, kwargs, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--calls", type=int, required=True)
    ap.add_argument("--workers", type=int, required=True)
    args = ap.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    key = sys.stdin.readline().strip() if args.calls else ""
    db = Store(root, key, args.calls)
    # A small first shard is executed on the frozen production code and
    # replayed offline before the rest of the same evaluation is enqueued.
    if not (root / "first_verified").exists():
        mark(root, "first_shard")
        execute(args.bank, root, db, [1], args.workers, limit=2)
        verify = Store(root)
        execute(args.bank, root, verify, [1], 6, limit=2, verify=True)
        verify.db.close()
        (root / "first_verified").write_text("verified 72 episodes, quarter 1\n")
    for q in (4, 1, 2, 3):
        mark(root, "executing", budget=q * 25)
        execute(args.bank, root, db, [q], args.workers)
        for t, n in [(1, 971), (2, 300), (3, 600)]:
            for m in NAMES:
                if len(list((root / f"q{q}" / f"T{t}" / m).glob("*.json.gz"))) != n:
                    raise ValueError((q, t, m))
        mark(root, "budget_finished", budget=q * 25)
    db.db.close()
    mark(root, "aggregating")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "teaching_pilot.named_export",
            str(root),
            "rules",
            "publication",
        ],
        check=True,
    )
    mark(root, "plotted", episodes=67356)


if __name__ == "__main__":
    os.umask(0o077)
    main()
