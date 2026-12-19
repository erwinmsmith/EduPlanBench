"""All learners, paired views and nine controllers. Resume via a private call ledger."""

import argparse
import concurrent.futures
import csv
import fcntl
import gzip
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

from ..engine import C
from ..jobs import Provider, dumps, stamp
from ..unitreview.materials import guide
from .agents import InvalidDecision, ReviewTeacher
from .bank import read
from .census import check, eligible
from .core import REPAIR, replay

PANEL = "F"


def version(bank):
    h = hashlib.sha256()
    root = Path("eduplan_v3")
    for p in (
        Path("design.json"),
        bank,
        *sorted(root.rglob("*.py")),
        *sorted(root.rglob("*.json")),
    ):
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def episode(task, kit, counts, name, view, seed, provider):
    teacher = ReviewTeacher(name, provider, seed, counts, kit)
    error = ""
    try:
        steps = replay(task, teacher, view, *kit)
        if [s.met for s in steps] != [r["met"] for r in teacher.trace]:
            raise RuntimeError("Score discrepancy")
    except InvalidDecision as exc:
        error = str(exc)
    agent = teacher.controller
    n = len(task.marks)
    hits = sum(row["met"] for row in teacher.trace)
    return {
        "method": name,
        "view": view,
        "cases": n,
        "hits": hits,
        "gsr": int(hits == n),
        "error": error,
        "trace": teacher.trace,
        "requests": agent.requests,
        "expanded": agent.expanded,
        "debug": agent.debug,
    }


def jobs(n, limit=None):
    for i in range(n if limit is None else min(limit, n)):
        for view in REPAIR:
            for method in C["controllers"]:
                yield i, view, method


def filename(folder, job):
    i, view, method = job
    return folder / "episodes" / view / method / f"{i:04d}.json.gz"


def report(folder, n, limit=None):
    rows = []
    stats = {(v, m): Counter() for v in REPAIR for m in C["controllers"]}
    for job in jobs(n, limit):
        p = filename(folder, job)
        if not p.exists():
            continue
        with gzip.open(p, "rt") as f:
            r = json.load(f)
        if (r["index"], r["view"], r["method"]) != job:
            raise ValueError("Wrong episode")
        s = stats[job[1:]]
        s.update(
            tasks=1,
            gsr=r["gsr"],
            hits=r["hits"],
            cases=r["cases"],
            malformed=int(bool(r["error"])),
            calls=len(r["requests"]),
            tokens=sum(z["tokens"] for z in r["requests"]),
            expanded=r["expanded"],
        )
    for (v, m), s in stats.items():
        if s["tasks"]:
            rows.append(
                dict(
                    view=v,
                    method=m,
                    **s,
                    success=s["gsr"] / s["tasks"],
                    pr=s["hits"] / s["cases"],
                )
            )
    if rows:
        tmp = folder / "summary.tmp"
        with tmp.open("w") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(folder / "summary.csv")
    return rows


def detach(folder):
    pid = os.fork()
    if pid:
        print("spawned", pid, flush=True)
        return True
    os.setsid()
    with open(folder / "server.log", "a") as log, open(os.devnull) as dev:
        os.dup2(dev.fileno(), 0)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    (folder / "pid").write_text(str(os.getpid()))
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--mode", choices=["live", "verify", "status"], default="status"
    )
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    bank = args.bank / (PANEL + ".gz")
    _, tasks, labels, books, weights = read(bank, PANEL)
    spec = guide()
    if args.pilot is not None and not 0 < args.pilot < len(tasks):
        parser.error("Invalid pilot size")
    total = len(list(jobs(len(tasks), args.pilot)))
    if args.mode == "status":
        rows = report(folder, len(tasks), args.pilot)
        print(
            "completed",
            sum(s["tasks"] for s in rows),
            "of",
            total,
            "format failures",
            sum(s["malformed"] for s in rows),
        )
        return
    lock = (folder / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    v = version(bank)
    manifest = folder / "version"
    if manifest.exists() and manifest.read_text() != v:
        raise RuntimeError("Code or bank changed, use a new run directory")
    manifest.write_text(v)
    if args.mode == "live" and not args.pilot:
        if not args.audit or not eligible(check(args.audit / "G", "G")):
            raise ValueError("G audit required")
        if check(args.audit / "F", "F")["bridge"]["tasks"] != len(tasks):
            raise ValueError("Roster mismatch")
        if not (folder / "verified_pilot").exists():
            raise ValueError("Verify the cached deployment pilot first")
    if args.mode == "live":
        print("Waiting for key on stdin", flush=True)
        key = sys.stdin.readline().strip()
        if not key:
            raise ValueError("Missing credential")
        if args.detach and detach(folder):
            return
    else:
        key = None
    provider = Provider(folder, key)
    pending = [
        j
        for j in jobs(len(tasks), args.pilot)
        if not key or not filename(folder, j).exists()
    ]
    random.Random(C["seed"]).shuffle(pending)
    print(
        stamp(),
        C["model"],
        args.mode,
        v,
        "pending",
        len(pending),
        "total",
        total,
        flush=True,
    )

    def execute(job):
        index, view, name = job
        file = filename(folder, job)
        t = tasks[index]
        g = t.request.module.course
        kit = books[g], labels[g], spec
        rec = episode(
            t, kit, weights(t.request)[0], name, view, C["seed"] + index, provider
        )
        data = dumps(dict(index=index, **rec))
        if not key:
            with gzip.open(file, "rt") as f:
                if f.read() != data:
                    raise RuntimeError(f"Replay mismatch {job}")
        else:
            file.parent.mkdir(exist_ok=True, parents=True)
            temp = file.with_suffix(".tmp")
            with gzip.open(temp, "wt") as f:
                f.write(data)
            temp.replace(file)
        with provider.lock:
            provider.finished += 1
            if provider.finished % 100 == 0:
                provider.report()

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(execute, job) for job in pending]
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
        except BaseException:
            provider.stop = True
            for f in futures:
                f.cancel()
            raise
    provider.report()
    rows = report(folder, len(tasks), args.pilot)
    if sum(s["tasks"] for s in rows) != total:
        raise RuntimeError("Incomplete run")
    if not key and args.pilot:
        if any(s["malformed"] for s in rows):
            raise RuntimeError("Pilot contains unresolved format failures")
        (folder / "verified_pilot").write_text(str(total))
    print(stamp(), "complete", total, flush=True)


if __name__ == "__main__":
    main()
