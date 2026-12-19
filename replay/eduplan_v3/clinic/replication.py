"""Use the gaps between previous submission windows. Retain complete runs only."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

from ..goals.source import interval as fourth
from ..handoff.source import interval as third
from ..offering.source import build, raw
from ..portfolio.source import load
from ..seminar.source import (
    SIZE,
    WIDTH,
    collect,
    previous,
    target_roster,
)
from ..seminar.source import (
    interval as first,
)
from .source import interval as fifth

GROUPS = ("chestnut", "mahogany", "sequoia", "acacia")


def interval(i):
    start = SIZE * (2 * (i // 4) + 1) // 256 + (4 * (i % 4) - 6) * WIDTH
    return start, start + WIDTH - 1


def windows(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Unexpected source size")
    with path.open("rb") as f:
        for i in range(512):
            a, b = interval(i)
            f.seek(a)
            yield f.read(b - a + 1)


def collect_final(chunks, seen, registered, decode=json.loads):
    bounds = [
        x
        for i in range(128)
        for x in (first(i), first(i, True), third(i), fourth(i), fifth(i))
    ]
    bounds.extend(interval(i) for i in range(512))
    bounds.sort()
    if (
        bounds[0][0] < 0
        or bounds[-1][1] >= SIZE
        or any(a[1] >= b[0] for a, b in pairwise(bounds))
    ):
        raise ValueError("Overlapping windows")
    return collect(
        chunks,
        seen,
        decode,
        registered=registered,
        custom=(GROUPS, interval),
        window_count=512,
    )


def generate(root, transfer, out):
    roster = target_roster(root / "entities/user.json")
    ids, records, digests = collect_final(
        windows(root / "relations/user-problem.json"), previous(root), roster
    )
    if digests != json.loads(Path(__file__).with_name("replication.json").read_text()):
        raise ValueError("Submission source mismatch")
    users = {k: {} for k in records}
    for uid, (k, i) in ids.items():
        users[k][i] = roster[uid]
    build(
        root,
        out,
        load(transfer, "catalog"),
        records,
        users,
        raw(root / "entities/problem.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "transfer", "out"):
        parser.add_argument(name, type=Path)
    generate(**vars(parser.parse_args()))
