"""Run separate course, interval and active-search diagnostics. No network or LLM."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ..curriculum.audit import csv_file
from ..offering.source import waves
from ..portfolio.source import load
from ..transfer.integrated import integrate
from .core import Ledger, RecentOperation, evaluate_pair, plan, play, replay, timeline
from .memory import (
    collisions,
    flexible,
    rectangles,
    squares,
    summarize,
    transfer_control,
)
from .search import bounds, held_out, series
from .source import manifest


def collect(root, library, slots, parts, arm):
    stats = Counter(
        contributing_tracks=0,
        recent_operation=0,
        new_cases=0,
        cross_day=0,
        returns=0,
        marked=0,
        links=0,
        unlinked=0,
        concurrent=0,
    )
    users = set()
    contributing = set()
    courses = set()
    days = {}
    rows = []
    groups = []
    sequences = []
    for part in parts:
        data = load(root, part)
        stats.update(
            **{
                f"sample_{k}": v
                for k, v in data["stats"].items()
                if k in ("sampled", "with_answers", "submissions")
            }
        )
        for t in data["streams" if arm == "extended" else "direct_streams"]:
            stats.update(tracks=1, submissions=sum(w["total"] for w in t["work"]))
            course = t["graph"]
            users.add((part, t["row"]))
            if course not in slots:
                continue
            book = library[course]
            history = timeline(book, slots[course], t["work"])
            stats.update(
                returns=len(history),
                marked=sum(bool(book.skills[i]) for b in history for i, y in b.marks),
            )
            events = list(replay(course, book, history))
            if events:
                stats.update(
                    recent_operation=sum(
                        ok
                        for row, ok in play(
                            course, book, history, RecentOperation(book)
                        )
                    )
                )
                contributing.add((part, t["row"]))
                courses.add(course)
                stats.update(
                    contributing_tracks=1,
                    links=len(events),
                    new_cases=len({x.goal.new for x in events}),
                )
            releases = waves(t["work"])
            for r in events:
                start = releases[r.start]["end"]
                end = releases[len(r.history) - 1]["start"]
                days[id(r)] = (int(end // 86400 - start // 86400), end - start)
                stats.update(cross_day=int(days[id(r)][0] > 0))
            choices = defaultdict(list)
            for r in events:
                choices[r.goal.new].append(r)
            groups.extend(choices.values())
            rows.extend(events)
            for s in series(course, book, history):
                if isinstance(s, str):
                    stats[s] += 1
                else:
                    sequences.append(s)
    stats.update(users=len(users), contributors=len(contributing), courses=len(courses))
    return dict(stats), rows, sequences, days, groups


def witness(lib, days, shared, left, right):
    b = lib[left.course]
    g = left.goal
    return {
        "course": b.name,
        "old": g.old + 1,
        "new": g.new + 1,
        "chapters": [b.labels[b.rank[i]] for i in (g.old, g.new)],
        "lag": left.lag,
        "lesson_case_base": 0,
        "same_batches": shared,
        "examples": [
            {
                "grades": r.grades,
                "calendar_days": days[id(r)][0],
                "gap_seconds": days[id(r)][1],
                "paper_sizes": [
                    sum(len(answers) for _, answers in p.paper)
                    for p in r.history[r.start :]
                ],
                "lesson": asdict(plan(b, g, *r.grades)),
            }
            for r in (left, right)
        ],
    }


def run(catalog, folder, out):
    out.mkdir(exist_ok=True, parents=True)
    lib, _ = integrate(load(catalog, "catalog"))
    slots = {k: dict(v) for k, v in load(folder, "slots").items()}
    splits = list(manifest())
    previous, testsplits = splits[:-2], splits[-2:]
    cover = []
    memory = []
    curves = []
    controls = []
    choice = []
    matched = []
    search = []
    tests = {}
    examples = {}
    for arm in ("direct", "extended"):
        pools = {}
        for label, parts in [("previous", previous), *((k, [k]) for k in testsplits)]:
            head = {"panel": arm, "sample": label}
            stats, rows, sequences, days, groups = collect(
                folder, lib, slots, parts, arm
            )
            pools[label] = (rows, sequences)
            cover.append({**head, **stats})
            choice.append({**head, **flexible(groups)})
            for label2, subset in (
                ("different_date", [r for r in rows if days[id(r)][0] > 0]),
                ("elapsed_day", [r for r in rows if days[id(r)][1] >= 86400]),
                ("new_error", [r for r in rows if not r.grades[1]]),
            ):
                for view, use_interval in (("course", False), ("interval", True)):
                    values, _ = summarize(subset, use_interval)
                    controls.append(dict(**head, subset=label2, view=view, **values))
            for name, interval in (("course", False), ("interval", True)):
                totals, scores = summarize(rows, interval)
                cases = sorted(collisions(rows, interval), key=lambda e: -e[0])
                if (cases[0][0] if cases else 0) != totals["depth"]:
                    raise RuntimeError("Suffix bound lacks a collision witness")
                blocks = list(rectangles(rows, interval))
                counts = Counter()
                for block in blocks:
                    # Each of these three values can be verified from the visible information alone.
                    if not all(
                        evaluate_pair(lib[r.course], r, Ledger, interval) for r in block
                    ):
                        raise RuntimeError("Failed live rectangle replay")
                    check, _ = summarize(block, interval)
                    if (check["current"], check["without_new"], check["ledger"]) != (
                        2,
                        2,
                        4,
                    ):
                        raise RuntimeError("Not a matched rectangle")
                    counts[(block[0].course, block[0].goal, block[0].lag)] += 1
                for (c, g, lag), n in counts.items():
                    matched.append(
                        dict(
                            **head,
                            course=lib[c].name,
                            old=g.old + 1,
                            new=g.new + 1,
                            lag=lag,
                            match=name + "_rectangle",
                            rectangles=n,
                        )
                    )
                memory.append(
                    dict(
                        **head,
                        view=name,
                        **totals,
                        conflicts=len(cases),
                        rectangles=len(blocks),
                        rectangle_records=len(
                            {id(r) for block in blocks for r in block}
                        ),
                    )
                )
                curves.extend(
                    dict(**head, view=name, previous=k, valid=v, total=len(rows))
                    for k, v in enumerate(scores)
                )
                examples[f"{arm}_{label}_{name}"] = [
                    witness(lib, days, *c) for c in cases
                ]
            for strict in (False, True):
                for square in squares(rows, strict):
                    square["course"] = lib[square["course"]].name
                    matched.append(dict(**head, **square))
            for view in ("menu", "roster", "history"):
                totals, branches = bounds(sequences, view)
                search.append(dict(**head, view=view, **totals))
                examples[f"{arm}_{label}_search_{view}"] = branches
        old, train = pools["previous"]
        tests[arm] = {}
        for label in testsplits:
            new, test = pools[label]
            tests[arm][label] = {
                "memory": transfer_control(old, new),
                "inspections": held_out(train, test),
            }
    for name, data in (
        ("coverage", cover),
        ("flexible", choice),
        ("subsets", controls),
        ("memory", memory),
        ("curve", curves),
        ("matched", matched),
        ("search", search),
    ):
        csv_file(out / (name + ".csv"), data)
    for name, data in (("held_out", tests), ("witnesses", examples)):
        (out / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("catalog", "folder", "out"):
        p.add_argument(n, type=Path)
    args = p.parse_args()
    run(args.catalog, args.folder, args.out)
