"""Verified complete-form coordinates, including repeated syllabus placements."""

import argparse
import json
from pathlib import Path

from ..bridge.source import save
from ..conference.source import build as prepare
from ..conference.source import manifest as previous
from ..offering import source as offers
from ..portfolio.source import load, ranges
from .materials import bind


def manifest():
    specs = previous()
    checked = [*ranges().values(), *[s["video"] for s in specs.values()]]
    parts = [("north", 5), ("south", 55), ("east", 45), ("west", 95)]
    for name, offset in parts:
        spec = json.loads(Path(__file__).with_name(name + ".json").read_text())
        if len(spec["video"]) != 16:
            raise ValueError("Incomplete sample")
        for i, (a, b, _) in enumerate(spec["video"]):
            if (
                a != 3179221944 * (100 * i + offset) // 1600
                or b - a + 1 != 4194304
                or any(l <= b and a <= r for part in checked for l, r, _ in part)
            ):
                raise ValueError("Unexpected sample geometry")
        checked.append(spec["video"])
        specs[name] = spec
    return specs


def placements(courses, owners, inventory, metadata, index):
    """Reverse the ordinal convention in offering.source.project only on complete forms."""
    library, graphs, handles, _ = index
    parents = {c["id"]: c["resource"] for c in courses}
    result = {}
    for exercise, places in owners.items():
        rows = metadata.get(exercise, {})
        if not offers.signature(rows, inventory[exercise]):
            continue
        for c, slot in sorted(places):
            if c not in graphs:
                continue
            g = graphs[c]
            b = library[g]
            titles = parents[c][slot]["titles"]
            pairs = []
            for ordinal, (_, _, h) in enumerate(sorted(set(rows.values()))):
                i = handles.get((c, h))
                if i is not None and titles and b.labels[b.rank[i]] == titles[0]:
                    pairs.append([ordinal, i])
            if pairs:
                result.setdefault(g, {})[str(slot)] = pairs
    return result


def index_forms(root, catalog, folder, items):
    with (root / "entities/course.json").open() as f:
        courses = list(map(json.loads, f))
    owners = offers.resources(courses)
    _, inventory = offers.exercise_index(
        root / "relations/exercise-problem.txt", owners, set()
    )
    data = offers.forms(items, inventory, {})
    index = offers.index_catalog(catalog, data, owners)
    save(folder, "placements", placements(courses, owners, inventory, data, index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "transfer", "folder"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    playback = prepare(opts.root, opts.transfer, opts.folder, specs=manifest())
    bind(opts.root, load(opts.transfer, "catalog"), opts.folder, *playback)
    index_forms(
        opts.root,
        load(opts.transfer, "catalog"),
        opts.folder,
        offers.raw(opts.root / "entities/problem.json"),
    )
