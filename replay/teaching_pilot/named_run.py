"""Run or replay the nine paper methods. Credentials are read from stdin only."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .flash_worker import complete
from .named_episodes import run
from .named_policy import NAMES
from .paper_bank import dataset, shorten
from .workshop_actor import dump


class Store:
    def __init__(self, root, key="", allowance=0):
        self.key = key
        self.limit = allowance
        self.root = Path(root)
        self.lock = threading.Lock()
        self.lanes = [threading.Lock() for _ in range(2048)]
        self.db = sqlite3.connect(
            self.root / "receipts.db", check_same_thread=False, isolation_level=None
        )
        self.db.execute("pragma journal_mode=WAL")
        self.db.execute("pragma synchronous=NORMAL")
        self.db.execute(
            "create table if not exists calls (id blob primary key, role text, answer blob, tokens integer, model text, stamp integer) without rowid"
        )
        self.done = 0
        self.usage = 0
        self.aborted = False

    def ask(self, role, prompt, obs):
        req = dump(
            dict(
                model="deepseek-flash",
                temperature=0,
                thinking={"type": "disabled"},
                max_tokens=1024,
                response_format={"type": "json_object"},
                messages=[
                    dict(role="system", content=prompt),
                    dict(role="user", content=dump(obs)),
                ],
            )
        )
        tag = hashlib.sha256(req.encode()).digest()
        with self.lanes[int.from_bytes(tag[:2], "big") % len(self.lanes)]:
            with self.lock:
                row = self.db.execute(
                    "select answer from calls where id=?", (tag,)
                ).fetchone()
            if row:
                ans = json.loads(zlib.decompress(row[0]))
            else:
                for retry in range(8):
                    with self.lock:
                        if (
                            self.aborted
                            or self.limit <= 0
                            or not self.key
                            or (self.root / "STOP").exists()
                        ):
                            raise RuntimeError(
                                "Paused or missing offline response: " + role
                            )
                        if (
                            self.done % 250 == 0
                            and shutil.disk_usage(self.root).free < 500_000_000
                        ):
                            raise RuntimeError("Insufficient free disk")
                        self.limit -= 1
                    try:
                        ans = complete(self.key, (tag.hex(), req))
                        break
                    except Exception as exc:
                        if (
                            str(exc).startswith(
                                (
                                    "HTTP 400",
                                    "HTTP 401",
                                    "HTTP 402",
                                    "HTTP 403",
                                    "Model mismatch",
                                )
                            )
                            or retry == 7
                        ):
                            self.aborted = True
                            raise
                        time.sleep(2**retry)
                with self.lock:
                    tokens = ans["usage"]["total_tokens"]
                    self.db.execute(
                        "insert into calls values (?,?,?,?,?,?)",
                        (
                            tag,
                            role,
                            zlib.compress(dump(ans).encode()),
                            tokens,
                            ans["model"],
                            int(time.time()),
                        ),
                    )
                    self.done += 1
                    self.usage += tokens
                    if self.done % 100 == 0:
                        print(
                            "api",
                            self.done,
                            "tokens",
                            self.usage,
                            "time",
                            int(time.time()),
                            flush=True,
                        )
            try:
                obj = json.loads(ans["answer"])
            except (TypeError, ValueError):
                obj = {}
            return tag.hex(), obj if isinstance(obj, dict) else {}


def filename(base, q, t, m, i, k):
    return base / f"q{q}" / f"T{t}" / m / f"{i:04}.{k}.json.gz"


def execute(
    bank,
    out,
    store,
    quarters,
    workers,
    limit=None,
    names=NAMES,
    verify=False,
    tracks=(1, 2, 3),
):
    sources = {t: dataset(bank, t) for t in tracks}

    def task(q, t, m, i, k, path):
        if path.exists() and not verify:
            return
        data = shorten(t, sources[t][i - 1], q)
        result = run(t, data, q, m, store, k)
        payload = dump(dict(track=t, id=i, quarter=q, run=result)).encode()
        if verify:
            if gzip.decompress(path.read_bytes()) != payload:
                raise RuntimeError(f"Replay mismatch {path}")
        else:
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
            tmp.replace(path)

    entries = []
    for q in quarters:
        for i in range(1, max(map(len, sources.values())) + 1):
            for t in tracks:
                if i > len(sources[t]) or (limit and i > limit):
                    continue
                for m in names:
                    for k in range(2 if t == 3 else 1):
                        p = filename(out, q, t, m, i, k)
                        if i == 1:
                            p.parent.mkdir(parents=True, exist_ok=True)
                        if verify or not p.exists():
                            entries.append((q, t, m, i, k, p))
    print("episodes", len(entries), "threads", workers, flush=True)
    # A small queue allows prompt cancellation on a missing receipt or API error.
    from concurrent.futures import FIRST_COMPLETED, wait

    work = iter(entries)
    futs = {}
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                while len(futs) < 2 * workers and (row := next(work, None)):
                    futs[pool.submit(task, *row)] = row
                if not futs:
                    break
                for f in wait(futs, return_when=FIRST_COMPLETED).done:
                    row = futs.pop(f)
                    try:
                        f.result()
                    except Exception:
                        print("error at", row[:5], flush=True)
                        raise
                    n += 1
                    if n % 100 == 0 or n == len(entries) or len(entries) < 100:
                        print("completed", n, "of", len(entries), row[:5], flush=True)
        except BaseException:
            store.aborted = True
            for f in futs:
                f.cancel()
            raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--quarters", nargs="+", type=int, choices=[1, 2, 3, 4], default=[4, 1, 2, 3]
    )
    ap.add_argument("--names", nargs="+", choices=NAMES, default=NAMES)
    ap.add_argument(
        "--tracks", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3]
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--calls", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify and a.calls:
        ap.error("Replay is offline")
    os.umask(0o077)
    a.out.mkdir(exist_ok=True, parents=True)
    key = sys.stdin.readline().strip() if a.calls else ""
    db = Store(a.out, key, a.calls)
    execute(
        a.bank, a.out, db, a.quarters, a.workers, a.limit, a.names, a.verify, a.tracks
    )
    print("done", db.done, "fresh receipts", db.usage, "tokens")
