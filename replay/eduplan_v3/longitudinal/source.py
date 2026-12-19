"""The earlier six cohorts and two independent small samples."""

import argparse
import json
from pathlib import Path

from ..offering.source import generate, panels
from ..portfolio.source import ranges


def manifest():
    previous = panels()
    earlier = [*ranges().values(), *[s["video"] for s in previous.values()]]
    for name, offset in (("release", 7), ("repeat", 9)):
        spec = json.loads(Path(__file__).with_name(name + ".json").read_text())
        if len(spec["video"]) != 16:
            raise ValueError("Incomplete sample")
        for i, (a, b, _) in enumerate(spec["video"]):
            if (
                a != 3179221944 * (10 * i + offset) // 160
                or b - a + 1 != 4194304
                or any(l <= b and a <= r for part in earlier for l, r, _ in part)
            ):
                raise ValueError("Unexpected sampling interval")
        earlier.append(spec["video"])
        previous[name] = spec
    return previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "catalog", "folder"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    generate(args.root, args.catalog, args.folder, manifest=manifest())
