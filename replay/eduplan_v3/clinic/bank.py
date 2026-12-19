"""Export only what's needed for private server replay. No raw records or dates."""

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from ..derivation.core import Request, Rule, Task
from ..longitudinal.core import Return
from ..seminar.core import Lesson
from ..unitreview.core import TOPIC


def export(path, panel, data):
    frame, tasks, labels, books, weights = data
    menus = {}
    pupils = {}
    rows = []
    for t in tasks:
        req = t.request
        pupils.setdefault(t.owner, len(pupils))
        menus.setdefault(req, len(menus))
        # Keep empty blocks so latest-return planning cannot reach further back.
        history = [[(i, y) for i, y in b.marks if i + 1 in req.past] for b in t.history]
        blocks = {v: i for i, v in enumerate(sorted(set(t.waves)))}
        rows.append(
            [
                t.owner[0],
                pupils[t.owner],
                menus[req],
                history,
                t.marks,
                [blocks[v] for v in t.waves],
            ]
        )
    payload = {
        "panel": panel,
        "frame": frame,
        "tasks": rows,
        "menus": [(asdict(req), weights(req)) for req in menus],
        "labels": labels,
        "media": {
            g: {i: books[g].media[i][TOPIC][0] for i in tags}
            for g, tags in labels.items()
        },
    }
    with gzip.open(path, "xt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def read(path, panel):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    if d["panel"] != panel:
        raise ValueError("Wrong panel")

    def rule(r):
        return Rule(tuple(r["parents"]), r["child"], r["prompt"])

    weights = {}
    for req, (counts, fallback) in d["menus"]:
        m = req["module"]
        lesson = Lesson(
            m["name"],
            m["course"],
            tuple(m["past"]),
            tuple(map(rule, m["rules"])),
            tuple(map(rule, m["contrasts"])),
        )
        q = Request(lesson, tuple(req["past"]), tuple(req["cases"]))
        if q in weights or q.cases != lesson.cases:
            raise ValueError("Invalid menu")
        weights[q] = tuple(map(tuple, counts)), fallback

    menus = list(weights)
    tasks = [
        Task(
            (group, pupil),
            menus[index],
            tuple(Return((), tuple(map(tuple, block))) for block in history),
            tuple(marks),
            tuple(waves),
        )
        for group, pupil, index, history, marks, waves in d["tasks"]
    ]
    labels = {
        g: {int(i): v for i, v in tags.items()} for g, tags in d["labels"].items()
    }
    books = {
        g: SimpleNamespace(media={int(i): {TOPIC: (v,)} for i, v in media.items()})
        for g, media in d["media"].items()
    }
    if len(tasks) != sum(r["tasks"] for r in d["frame"] if r["arm"] == "streams"):
        raise ValueError("Incomplete panel")
    return d["frame"], tasks, labels, books, weights.__getitem__


if __name__ == "__main__":
    from .audit import PANELS, inputs

    p = argparse.ArgumentParser()
    for field in ("transfer", "old", "new", "path"):
        p.add_argument(field, type=Path)
    p.add_argument("panel", choices=tuple(PANELS))
    args = p.parse_args()
    export(args.path, args.panel, inputs(args.transfer, args.old, args.new, args.panel))
