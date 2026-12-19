"""Unseen complete student runs from a fourth set of disjoint submission windows."""

import argparse
import json
from pathlib import Path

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
    interval as earlier,
)

GROUPS = ("alder", "spruce", "rowan", "yew")


def interval(i):
    start = SIZE * (2 * i + 1) // 256 + 7 * WIDTH
    return start, start + 3 * WIDTH - 1


def windows(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Unexpected source size")
    with path.open("rb") as f:
        for i in range(128):
            a, b = interval(i)
            f.seek(a)
            yield f.read(b - a + 1)


def collect_new(chunks, seen, registered, decode=json.loads):
    # Complete runs in the sorted file cannot straddle two disjoint windows.
    # Partial runs from either end are always thrown away.
    for i in range(128):
        a, b = interval(i)
        if a <= earlier(i, True)[1] or (i < 127 and b >= third(i + 1)[0]) or b >= SIZE:
            raise ValueError("Panel overlap")
    return collect(
        chunks, seen, decode, registered=registered, custom=(GROUPS, interval)
    )


def generate(root, transfer, out):
    roster = target_roster(root / "entities/user.json")
    ids, records, digests = collect_new(
        windows(root / "relations/user-problem.json"), previous(root), roster
    )
    if digests != json.loads(Path(__file__).with_name("windows.json").read_text()):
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
