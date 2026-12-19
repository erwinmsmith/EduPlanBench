"""Optional operation-level review of course edges. Never read grades to assign skills."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ..bridge.source import save
from ..pathway.source import digest
from ..portfolio.source import load
from .core import Graph


def restrict(data, rubric):
    by_stem = defaultdict(set)
    for label, keys in rubric.items():
        for key in keys:
            by_stem[key].add(label)
    annotations = {
        h: sorted(by_stem.get(digest(stem), ())) for h, stem in data["stems"].items()
    }
    graphs = {}
    for k, spec in data["graphs"].items():
        annotated = dict(spec, skills={h: annotations[h] for h in spec["nodes"]})
        graph = Graph(annotated, data["materials"])
        # Catalog reachability must not depend on any learner or future case.
        reachable = graph.active(spec["nodes"])
        annotated["nodes"] = reachable
        annotated["order"] = [h for h in spec["order"] if h in reachable]
        annotated["skills"] = {h: annotations[h] for h in reachable}
        graphs[k] = annotated
    return {**data, "graphs": graphs}


def generate(source, out):
    if source.resolve() == out.resolve():
        raise ValueError("Keep the original banks for matched comparisons")
    rubric = json.loads(Path(__file__).with_name("skills.json").read_text())
    data = restrict(load(source, "catalog"), rubric)
    save(out, "catalog", data)
    for split in ("development", "validation", "fresh"):
        for suffix in ("", "_stream"):
            name = split + suffix
            bank = load(source, name)
            # Keep exactly the original episodes, including singletons.
            for e in bank["episodes"]:
                nodes = data["graphs"][e["graph"]]["nodes"]
                e["series"] = [
                    [a, {h: v for h, v in delta.items() if h in nodes}]
                    for a, delta in e["series"]
                    if delta.keys() & nodes.keys()
                ]
            save(out, name, bank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.source, args.output)
