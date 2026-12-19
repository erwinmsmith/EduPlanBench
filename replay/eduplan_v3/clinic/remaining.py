"""Unused intervals of user-problem.json, in byte order, with complete runs only."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

from ..goals.source import interval as fourth
from ..handoff.source import interval as third
from ..offering.source import build, raw
from ..portfolio.source import load
from ..seminar.source import SIZE, collect, previous, target_roster
from ..seminar.source import interval as first
from .replication import interval as sixth
from .source import interval as fifth

GROUPS = ("alder", "beech", "hazel", "poplar")


def complement():
    used = [
        x
        for i in range(128)
        for x in (first(i), first(i, True), third(i), fourth(i), fifth(i))
    ]
    used.extend(sixth(i) for i in range(512))
    boundaries = [(-1, -1), *sorted(used), (SIZE, SIZE)]
    gaps = []
    for (_, end), (start, _) in pairwise(boundaries):
        if end >= start:
            raise ValueError("Previous panels overlap")
        if end + 1 < start:
            gaps.append((end + 1, start - 1))
    return tuple(gaps)


def collect_remaining(chunks, seen, registered, decode=json.loads):
    bounds = complement()
    return collect(
        chunks,
        seen,
        decode,
        registered=registered,
        custom=(GROUPS, bounds.__getitem__),
        window_count=len(bounds),
    )


def windows(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Unexpected source size")
    with path.open("rb") as f:
        for a, b in complement():
            f.seek(a)
            yield f.read(b - a + 1)


def generate(root, transfer, out):
    roster = target_roster(root / "entities/user.json")
    ids, records, digests = collect_remaining(
        windows(root / "relations/user-problem.json"), previous(root), roster
    )
    if digests != json.loads(Path(__file__).with_name("remaining.json").read_text()):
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
