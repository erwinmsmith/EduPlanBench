"""Local reconstruction and matched policy replay for the MathDial question bank."""

import argparse
import csv
import gzip
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .active_questions import Seminar, topics, worked_line
from .question_policy import Forecast, Planner

POLICIES = {
    "history": ("adaptive", "ordered", "immediate", "linked"),
    "numbers": ("adaptive",),
    "current": ("adaptive",),
}


def play(topic, forecast, strategy):
    room = Seminar(topic)
    teacher = Planner(topic.lesson, forecast, strategy)
    while (view := room.observe()) is not None:
        action = teacher.choose(view)
        teacher.update(room.present(action))
    return room


def material(page):
    """Check the executable sequence, including the hidden answer key and hints."""
    solve = page.begin()
    guided = page.begin()
    steps = []
    while (q := solve.question()) is not None:
        k = solve.step
        if q != guided.question():
            raise ValueError("Inconsistent prompts")
        setup, _ = worked_line(page.lesson, k)
        value = page.lesson.nodes[k].stated
        if solve.answer("", value) or not solve.answer(setup, value):
            raise ValueError("Expected a valid setup and result")
        steps.append(
            {"step": k, "question": q, "hint": guided.hint(), "key": guided.explain()}
        )
    if solve.status != "solved" or guided.status != "explained":
        raise RuntimeError("Incomplete practice")
    replay = solve.revisit()
    if replay:
        setup, amount = replay._key
        steps[-1]["comparison"] = {
            "question": replay.question(),
            "setup": setup,
            "value": str(amount),
        }
        if replay.answer(
            setup, page.lesson.nodes[page.step].stated
        ) or not replay.answer(setup, amount):
            raise ValueError("Replaying the earlier input must change the result")
    return steps


def study(source, bank, out, limit=None, export=False):
    if limit is not None and limit < 1:
        raise ValueError("The limit must be positive")
    out.mkdir(exist_ok=True, parents=True)
    all_topics = topics(source, bank)
    train = [t for t in all_topics if not t.bank and t.cases]
    test = [t for t in all_topics if t.bank][:limit]
    counts = {
        "training_questions": len(train),
        "training_dialogues": sum(len(t.cases) for t in train),
        "bank_questions": sum(t.bank for t in all_topics),
        "questions": len(test),
        "eligible": sum(bool(t.cases) for t in test),
        "multiple_cases": sum(len(t.cases) > 1 for t in test),
        "records": sum(t.records for t in test),
        "eligible_dialogues": sum(len(t.cases) for t in test),
        "exchanges": sum(len(c.steps) for t in test for c in t.cases),
    }
    print(json.dumps(counts), flush=True)
    results = []
    for topic in test:
        results.append(
            {
                "unit": topic.unit,
                "records": topic.records,
                "eligible_cases": len(topic.cases),
                "rounds": max((len(c.steps) for c in topic.cases), default=0),
                "status": "eligible"
                if topic.cases
                else (
                    "no_verified_dependency"
                    if not topic.lesson.linked
                    else "no_readable_dialogue"
                ),
            }
        )
    report = {"population": counts, "policies": {}}
    with ExitStack() as stack:
        if export:
            private = stack.enter_context(
                gzip.open(out / "T2_lessons.jsonl.gz", "wt", encoding="utf-8")
            )
        for mode, policies in POLICIES.items():
            model = Forecast(mode, train)
            for strategy in policies:
                name = mode if strategy == "adaptive" else strategy
                totals = Counter()
                for row, topic in zip(results, test, strict=True):
                    if not topic.cases:
                        continue
                    room = play(topic, model, strategy)
                    score = room.score()
                    pages = {
                        k: material(page)
                        for k, page in sorted(room.worksheet().items())
                    }
                    if sum(len(v) == 2 for v in pages.values()) != score["personal"]:
                        raise RuntimeError(
                            "Mismatch between scored and executable practice"
                        )
                    if (
                        sum("comparison" in v[-1] for v in pages.values())
                        != score["consequence"]
                    ):
                        raise RuntimeError("Missing contrast exercise")
                    score["calculations"] = (
                        sum(map(len, pages.values())) + score["consequence"]
                    )
                    totals.update(score)
                    row.update({f"{name}_{k}": v for k, v in score.items()})
                    if export:
                        choices = [
                            None
                            if act is None
                            else {"type": type(act).__name__, **asdict(act)}
                            for act in room.publications
                        ]
                        record = {
                            "unit": topic.unit,
                            "policy": name,
                            "actions": choices,
                            "practice": pages,
                            "scores": score,
                        }
                        private.write(json.dumps(record, ensure_ascii=False) + "\n")
                report["policies"][name] = dict(totals)
                print(name, json.dumps(dict(totals)), flush=True)
    with (out / "T2_questions.csv").open("w", newline="", encoding="utf-8") as f:
        fields = dict.fromkeys(k for row in results for k in row)
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(results)
    (out / "T2_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--export", action="store_true", help="Save private exercises, hints and keys"
    )
    study(**vars(parser.parse_args()))
