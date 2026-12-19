"""Cohort construction from complete student runs in disjoint submission windows."""

import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path

from ..bridge.source import bank
from ..derivation.source import manifest
from ..offering.source import USERS, build, raw, registrations
from ..pathway.source import blocks, catalog
from ..portfolio.source import load

COURSES = frozenset(("C_883345", "C_770738"))
SIZE = 22453311654
WIDTH = 8388608
PANELS = ("ash", "elm", "lime", "oak")

REPLICA = ("birch", "pine", "fir", "willow")


def interval(i, replication=False):
    start = SIZE * (2 * i + 1) // 256 - WIDTH + (4 * WIDTH if replication else 0)
    return start, start + 3 * WIDTH - 1


def previous(root):
    videos = catalog(root, bank())[0]
    seen = set()
    for spec in manifest(linked=True).values():
        for chunk in blocks(root / "relations/user-video.json", spec["video"]):
            for row in map(json.loads, chunk.splitlines()[1:-1]):
                if any(x["video_id"] in videos for x in row["seq"]):
                    if row["user_id"] in seen:
                        raise ValueError("Repeated reference student")
                    seen.add(row["user_id"])
    return seen


def complete(chunk, decode=json.loads):
    """The first and last visible ID may have additional rows outside the window."""
    entries = map(decode, chunk.splitlines()[1:-1])
    last = None
    for n, (user, rows) in enumerate(groupby(entries, key=lambda r: r["user_id"])):
        if last and last[0] >= user:
            raise ValueError("Unsorted student run")
        if n > 1:
            yield last
        last = user, tuple(rows)


def collect(
    chunks,
    seen,
    decode=json.loads,
    *,
    replication=False,
    registered=None,
    custom=None,
    window_count=128,
):
    panels = REPLICA if replication else PANELS

    def bounds(i):
        return interval(i, replication)

    if custom is not None:
        panels, bounds = custom
    encountered = set()
    roster = {}
    samples = {name: [] for name in panels}
    receipts = []
    for i, chunk in enumerate(chunks):
        a, b = bounds(i)
        if len(chunk) != b - a + 1:
            raise ValueError("Wrong byte range")
        receipts.append(hashlib.sha256(chunk).hexdigest())
        cohort = panels[i % len(panels)]
        for user, rows in complete(chunk, decode):
            if user in seen:
                continue
            if user in encountered:
                raise ValueError("Repeated student")
            encountered.add(user)
            if registered is not None and user not in registered:
                continue
            log = sorted(
                (r["submit_time"], r["problem_id"], r["is_correct"])
                for r in rows
                if r["submit_time"] and r["is_correct"] in (0, 1)
            )
            if not log:
                continue
            roster[user] = (cohort, len(samples[cohort]))
            samples[cohort].append(log)
    if len(receipts) != window_count:
        raise ValueError("Missing window")
    return roster, samples, receipts


def restrict(samples, rosters):
    final = {}
    users = {}
    for k, records in samples.items():
        final[k] = []
        users[k] = {}
        for i, log in enumerate(records):
            profile = rosters.get(k, {}).get(i)
            if COURSES.intersection(registrations(profile)):
                users[k][len(final[k])] = profile
                final[k].append(log)
    return final, users


def read_chunks(path, replication=False):
    if path.stat().st_size != SIZE:
        raise ValueError("Unexpected submission file")
    with path.open("rb") as f:
        for i in range(128):
            a, b = interval(i, replication)
            f.seek(a)
            yield f.read(b - a + 1)


def target_roster(path):
    digest = hashlib.sha256()
    users = {}
    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            row = json.loads(line)
            profile = (row["course_order"], row["enroll_time"])
            if COURSES.intersection(registrations(profile)):
                if row["id"] in users:
                    raise ValueError("Repeated profile")
                users[row["id"]] = profile
    if digest.hexdigest() != USERS:
        raise ValueError("Wrong student source")
    return users


def generate(root, transfer, out, replication=False):
    path = root / "relations/user-problem.json"
    roster = target_roster(root / "entities/user.json")
    seen = previous(root)
    for replica in [False, True] if replication else [False]:
        ids, samples, digests = collect(
            read_chunks(path, replica), seen, replication=replica, registered=roster
        )
        receipt = "replication.json" if replica else "windows.json"
        if digests != json.loads(Path(__file__).with_name(receipt).read_text()):
            raise ValueError("Submission source mismatch")
        seen.update(ids)
    users = {k: {} for k in samples}
    for uid, (k, i) in ids.items():
        users[k][i] = roster[uid]
    inputs, rosters = restrict(samples, users)
    build(
        root,
        out,
        load(transfer, "catalog"),
        inputs,
        rosters,
        raw(root / "entities/problem.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "transfer", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--replication", action="store_true")
    opts = parser.parse_args()
    generate(opts.root, opts.transfer, opts.out, opts.replication)
