"""Reuse the verified course, placement and enrollment pipeline with two more samples."""

import argparse
import json
from pathlib import Path

from ..bridge.source import bank, save
from ..offering.source import generate, raw
from ..pathway.source import catalog as videos
from ..portfolio.source import load, ranges
from ..transfer.integrated import integrate
from ..unitreview.materials import guide, resolve
from ..unitreview.source import index_forms
from ..unitreview.source import manifest as earlier


def manifest():
    prior = earlier()
    blocks = [*ranges().values(), *[r["video"] for r in prior.values()]]
    for name, offset in (("alpha", 350), ("beta", 850), ("gamma", 25), ("delta", 525)):
        data = json.loads(Path(__file__).with_name(name + ".json").read_text())
        if len(data["video"]) != 16:
            raise ValueError("Missing stratum")
        for i, (a, b, _) in enumerate(data["video"]):
            if (
                a != 3179221944 * (1000 * i + offset) // 16000
                or b - a + 1 != 4194304
                or any(l <= b and a <= r for block in blocks for l, r, _ in block)
            ):
                raise ValueError("Unexpected sample geometry")
        blocks.append(data["video"])
        prior[name] = data
    return prior


def build(root, transfer, folder, *, samples=None):
    generate(
        root, transfer, folder, manifest=manifest() if samples is None else samples
    )
    catalog = load(transfer, "catalog")
    index_forms(root, catalog, folder, raw(root / "entities/problem.json"))
    ids = videos(root, bank())[0]
    spec = guide()["mapping"]
    courses = {
        g: catalog["graphs"][key]["course"]
        for key, (g, _) in integrate(catalog)[1].items()
        if g in spec
    }
    with (root / "entities/course.json").open() as f:
        sources = {
            c["id"]: c["resource"]
            for c in map(json.loads, f)
            if c["id"] in courses.values()
        }
    save(
        folder,
        "lectures",
        {
            g: {
                code: resolve(sources[courses[g]], ids, code)
                for code in sorted(set(items.values()))
            }
            for g, items in spec.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "transfer", "folder"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    build(opts.root, opts.transfer, opts.folder)
