"""Rebuild the private return and playback caches using the existing sampled frame."""

import argparse
import json
from pathlib import Path

from ..bridge.source import bank
from ..longitudinal.source import manifest as original
from ..offering.source import generate, profiles
from ..pathway.source import blocks, catalog
from ..portfolio.source import load, ranges
from .exposure import align


def manifest():
    specs = original()
    previous = [*ranges().values(), *[s["video"] for s in specs.values()]]
    for name, offset in (("spring", 15), ("autumn", 65)):
        spec = json.loads(Path(__file__).with_name(name + ".json").read_text())
        if len(spec["video"]) != 16:
            raise ValueError("Incomplete sample")
        for i, (a, b, _) in enumerate(spec["video"]):
            if (
                a != 3179221944 * (100 * i + offset) // 1600
                or b - a + 1 != 4194304
                or any(l <= b and a <= r for part in previous for l, r, _ in part)
            ):
                raise ValueError("Overlapping sample")
        previous.append(spec["video"])
        specs[name] = spec
    return specs


def build(root, transfer, folder, *, specs=None):
    specs = manifest() if specs is None else specs
    generate(root, transfer, folder, manifest=specs)
    ids = catalog(root, bank())[0]
    positions = {}
    samples = {}
    for k, spec in specs.items():
        samples[k] = []
        for raw in blocks(root / "relations/user-video.json", spec["video"]):
            for line in raw.splitlines()[1:-1]:
                row = json.loads(line)
                seq = [
                    (r["video_id"], r["segment"])
                    for r in row["seq"]
                    if r["video_id"] in ids
                ]
                if seq:
                    if row["user_id"] in positions:
                        raise ValueError("Learner overlap")
                    positions[row["user_id"]] = k, len(samples[k])
                    samples[k].append(seq)
    rosters = profiles(root / "entities/user.json", positions)
    align(
        folder,
        load(transfer, "catalog"),
        ids,
        samples,
        rosters,
    )
    return ids, samples, rosters


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "transfer", "folder"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    build(args.root, args.transfer, args.folder)
