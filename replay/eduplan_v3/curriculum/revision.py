"""Which already prepared explanations have to change after a new grade?"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..portfolio.source import load
from .audit import csv_file
from .core import Classroom, Graph, Review
from .proof import minimum_order


def origins(review):
    return set().union(*review.sources)


def options(review, h):
    """Every possible immediate parent at the minimum number of lecture starts.

    Delete h before checking support to prevent circular justifications.
    Each source peer component can be rooted anywhere. A simple path to
    a parent touches at most one such component and can be extended by
    forward propagation. None denotes an explicit new explanation.
    """
    roots = origins(review)
    reachable = (review.correct | roots) - {h}
    while True:
        add = {
            q for q in review.errors - reachable - {h} if review.parents[q] & reachable
        }
        if not add:
            break
        reachable.update(add)
    return review.parents[h] & reachable | ({None} if h in roots else set())


def forced(before, after):
    """A sufficient certificate of obligatory edits even after free additions."""
    shared = before.errors & after.errors
    changed = {h for h in shared if options(before, h).isdisjoint(options(after, h))}
    # One of these cases had to be the old root. No old root choice can survive.
    lost = [s for s in before.sources if s <= shared and s.isdisjoint(origins(after))]
    lower = len(changed) + sum(not s & changed for s in lost)
    return changed, lost, lower


def evaluate(folder, split, panel, clock, graphs):
    totals = Counter()
    users = set()
    events = set()
    menus = defaultdict(list)
    examples = []
    stream = clock == "submission"
    src = load(folder, split + ("_stream" if stream else ""))
    for ep in src["episodes"]:
        g = graphs[ep["graph"]]
        if (g.spec["panel"] == "course") != (panel == "course"):
            continue
        last = None
        history = {}
        runner = Classroom(g)
        plan_list = []
        edits = 0
        totals["episodes"] += 1
        for index, (tick, batch) in enumerate(ep["series"]):
            delta = runner.reveal(tick, {h: y for h, (y, direct) in batch.items()})
            history.update(delta)
            active = g.active(history)
            if not active.keys() & delta.keys():
                continue
            current = Review(g, active)
            stats = runner.submit(current.plan())
            if stats["starts"] != len(current.sources):
                raise RuntimeError("Suboptimal draft")
            totals["checkpoints"] += 1
            plan_list.append(current)
            for h in current.errors:
                menus[ep["graph"], h].append(options(current, h))
            if last is not None:
                old = last.errors & current.errors
                changed, lost, bound = forced(last, current)
                became = last.cold & current.warm
                totals.update(
                    updates=1,
                    with_old=int(bool(old)),
                    shared_errors=len(old),
                    edit_events=int(bound > 0),
                    edits_at_least=bound,
                    exact_item_change=int(bool(changed)),
                    newly_supported=int(bool(became)),
                    on_success=int(bool(bound) and all(delta.values())),
                    on_failure=int(bool(bound) and not any(delta.values())),
                )
                if bound:
                    edits += 1
                    users.add(ep["row"])
                    events.add((ep["row"], tick, tuple(sorted(delta))))
                    examples.append(
                        {
                            "graph": ep["graph"],
                            "row": ep["row"],
                            "update": index,
                            "before": last.grades,
                            "after": current.grades,
                            "delta": delta,
                            "forced_items": sorted(changed),
                            "lost_roots": [sorted(s) for s in lost],
                            "newly_supported": sorted(became),
                            "lower": bound,
                        }
                    )
            last = current
        if len(plan_list) > 1:
            totals["repeat"] += 1
            totals["edited"] += bool(edits)
            totals["fixed_order_impossible"] += minimum_order(plan_list) is None
    totals["edit_users"] = len(users)
    totals["unique_edit_batches"] = len(events)
    totals["items"] = len(menus)
    totals["recurrent_items"] = sum(len(li) > 1 for li in menus.values())
    totals["multiple_templates_needed"] = sum(
        not set.intersection(*li) for li in menus.values()
    )
    path = folder / (split + "_" + panel)
    path.mkdir(exist_ok=True)
    (path / (clock + "_edits.json")).write_text(json.dumps(examples, sort_keys=True))
    return dict(split=split, panel=panel, clock=clock, **totals)


def run(folder):
    data = load(folder, "catalog")
    graphs = {k: Graph(g, data["materials"]) for k, g in data["graphs"].items()}
    rows = [
        evaluate(folder, s, p, c, graphs)
        for s in ("development", "validation", "fresh")
        for p in ("original", "course")
        for c in ("day", "submission")
    ]
    csv_file(folder / "revision.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
