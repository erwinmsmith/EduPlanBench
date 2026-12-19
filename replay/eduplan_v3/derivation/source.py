"""Reproduce the two reserved cohorts alongside the eighteen reference groups."""

import argparse
import json
from pathlib import Path

from ..portfolio.source import ranges
from ..rounds.source import build
from ..rounds.source import manifest as earlier

NEW = ("iris", "lotus")
EXTRA = ("maple", "cedar")


def manifest(*, linked=False):
    prior = earlier()
    blocks = [*ranges().values(), *[r["video"] for r in prior.values()]]
    groups = list(zip(NEW, (75, 575), strict=True))
    if linked:
        groups.extend(zip(EXTRA, (175, 675), strict=True))
    for name, offset in groups:
        data = json.loads(Path(__file__).with_name(name + ".json").read_text())
        if len(data["video"]) != 16:
            raise ValueError("Missing stratum")
        for i, (a, b, _) in enumerate(data["video"]):
            if (
                a != 3179221944 * (1000 * i + offset) // 16000
                or b - a + 1 != 4194304
                or any(l <= b and a <= r for block in blocks for l, r, _ in block)
            ):
                raise ValueError("Overlapping or unexpected sample")
        blocks.append(data["video"])
        prior[name] = data
    return prior


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "transfer", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--linked", action="store_true")
    args = parser.parse_args()
    build(args.root, args.transfer, args.folder, samples=manifest(linked=args.linked))
