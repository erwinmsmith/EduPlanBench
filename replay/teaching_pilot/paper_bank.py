"""Deserialize the three frozen, private panels and build public agenda inputs."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import transfer_cycle as tc
from .casebook_room import Casebook
from .clinic_curriculum import reconnect
from .course_practice import Term
from .paper_api import ask_order
from .practice_class import Exercise, Module, kernels
from .solution_study import material, status


def dataset(bank, track):
    bank = Path(bank)
    if track == 2:
        topics = material(bank / "source.jsonl.gz", bank / "T2.jsonl")
        if any(status(t) != "ready" for t in topics):
            raise ValueError("Incomplete MathDial reference")
        return topics
    path = "reviews.jsonl.gz" if track == 1 else "courses.jsonl.gz"
    with gzip.open(bank / path) as f:
        rows = list(map(json.loads, f))
    if track == 3:
        k = kernels(json.loads((bank / "transitions.json").read_text()))
        return [(r, k) for r in rows if r["sample"] == "roster"]
    return rows


def review(r):
    spec = json.loads(Path(tc.__file__).with_name("transfer_goals.json").read_text())[
        r["course"]
    ]
    book = SimpleNamespace(text=r["text"], rank=r["rank"])
    return tc.calendar(book, spec, r["history"], r["roots"], dict(r["rate"]))


def room(t):
    return Casebook(
        reconnect(t.lesson), t.question, [c.record.turns for c in t.cases], t.draft
    )


def term(data):
    row, k = data
    out = []
    for p in row["parts"]:
        exercises = tuple(
            tuple(
                Exercise(x["item"], tuple(x["axes"]), np.array(x["correct"]))
                for x in group
            )
            for group in p["practice"]
        )
        out.append(
            Module(
                tuple(p["skills"]),
                np.array(p["prior"]),
                tuple(p["dates"]),
                exercises,
                tuple(p["exams"]),
                np.array(p["forecast"]),
                np.array(p["grade"]),
                tuple(map(tuple, p["goals"])),
            )
        )
    t = Term(out, k)
    if "quarter" in row:
        t.dates = t.dates[: steps(len(t.dates), row["quarter"])]
    return t


def steps(n, quarter):
    if quarter not in range(1, 5):
        raise ValueError("Expected a quarter from one to four")
    return (n * quarter + 3) // 4


def shorten(track, data, quarter):
    """Declare a deadline before any planning. Keep the full-course denominators."""
    if quarter == 4:
        return data
    if track == 1:
        valid = [i for i, day in enumerate(data["history"]) if day]
        last = valid[steps(len(valid), quarter) - 1] + 1 if valid else 0
        return dict(data, history=data["history"][:last])
    if track == 3:
        return dict(data[0], quarter=quarter), data[1]
    return data


def public_head(t, j, r, p):
    i = t.owners[j]
    op = t.option(j, r)
    z = t.parts[i]
    skills = [z.skills[a] for a in op.update.task.axes]
    return {
        "skills": skills,
        "stock": int(t.sizes[j] - r),
        "success": round(float(p[i] @ op.update.prob), 6),
        "change": round(float(p[i] @ op.value), 7),
        "coverage": sum(bool(set(skills) & set(v)) for v in z.goals),
    }


def agenda(track, data, api, quarter=4):
    if track == 1:
        c = review(data)
        options = [
            {
                "goal": g,
                "lesson": c.lessons[g],
                "checks": [c.days[k] for k in c.initial[g]],
                "applications": [c.days[k] for k in c.final[g]],
            }
            for g in c.lessons
        ]
        context = data["course"]
    elif track == 2:
        b = room(data)
        view = b.view(data.draft, [], steps(max(map(len, b.records)), quarter))
        options = view.pop("group")
        context = view
    else:
        t = term(data)
        if not t.dates:
            return ([], None, "forced")
        p = [z.prior for z in t.parts]
        options = [public_head(t, j, 0, p) for j in range(len(t.queues))]
        context = {
            "periods": len(t.dates),
            "targets": [goal for part in t.parts for goal in part.goals],
        }
    return ask_order(api, track, options, context)
