"""Make raw public workbooks without giving the teacher the reference solution graph."""

import argparse
import json
import os
from pathlib import Path

from .active_questions import topics
from .calculations import render
from .quantity_return import clause_calculations
from .reasoning_class import sentences
from .reasoning_plan import split
from .workshop_actor import dump


def calculations(reply):
    """All explicit calculations, including ones unrelated to a reference solution."""
    return [
        ((j, n), eq)
        for j, line in sentences(reply).items()
        for n, eq in enumerate(clause_calculations(line))
    ]


def visible(reply):
    return [
        {
            "id": idx,
            "sentence": eq.line,
            "calculation": render(eq.tree),
            "claimed": str(eq.stated),
        }
        for idx, (_, eq) in enumerate(calculations(reply))
    ]


def classroom(topic, upcoming):
    lengths = [len(c.record.turns) for c in topic.cases]
    rounds = []
    for t in range(1, max(lengths, default=0) + 1):
        batch = []
        for i, c in enumerate(topic.cases):
            if t <= lengths[i]:
                history = c.record.turns[:t]
                batch.append(
                    {
                        "case": i,
                        "end": lengths[i],
                        "history": history,
                        "work": visible(history[-1][1]),
                    }
                )
        rounds.append(batch)
    return {
        "problem": topic.question,
        "draft": topic.draft,
        "rounds": rounds,
        "preview": upcoming,
    }


def groups(source, bank, limit=None):
    if limit is not None and limit <= 0:
        raise ValueError("A prefix must contain at least one problem")
    _, cases = split(topics(source, bank))
    public = [
        classroom(t, cases[i + 1].question if i + 1 < len(cases) else None)
        for i, t in enumerate(cases[:limit])
    ]
    return cases[:limit], public


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("bank")
    parser.add_argument("public", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    _, views = groups(args.source, args.bank, args.limit)
    args.public.write_text(dump(views) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "questions": len(views),
                "rounds": sum(len(v["rounds"]) for v in views),
                "authors": sum(
                    bool(r["work"])
                    for v in views
                    for batch in v["rounds"]
                    for r in batch
                ),
            }
        )
    )
