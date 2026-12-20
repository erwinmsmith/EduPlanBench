"""Replay MathDial tutorial classes. Keep the optional trace file private."""

import argparse
import csv
import gzip
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .active_questions import topics, worked_line
from .tutorial_class import TutorialClass
from .tutorial_plan import STRATEGIES, Instructor


def practice(room, i):
    book = room.workbook(i)
    steps = []
    for k in book.steps:
        page = book.questions()[k]
        setup, _ = worked_line(room.lesson, k)
        value = room.lesson.nodes[k].stated
        if book.answer(k, "", value) or not book.answer(k, setup, value):
            raise ValueError("Exercise requires both the method and result")
        steps.append({"step": k, "question": page, "setup": setup, "value": str(value)})
    if book.questions():
        raise ValueError("Unfinished workbook")
    for page in steps:
        k = page["step"]
        if k not in book.exercises:
            continue
        exercise = book.exercises[k]
        page["issued"] = exercise.issued
        page["feedback"] = asdict(room.returned[i, k])
        page["personal"] = exercise.personal
        if exercise.earlier:
            page["claim_round"] = exercise.earlier.at[0]
            page["diagnosis_round"] = exercise.attached or exercise.issued
        if exercise.previous:
            p = exercise.action.parent
            if (
                p not in page["question"]["your_results"]
                or room.returned[i, p].time > exercise.issued
                or (
                    room.returned[i, p].time == exercise.issued
                    and room.returned[i, p].route != "recorded"
                )
            ):
                raise ValueError("Missing previous application")
        alt = book.revisit(k)
        if alt:
            setup, amount = alt._key
            page["comparison"] = {
                "question": alt.question(),
                "setup": setup,
                "value": str(amount),
            }
            if alt.answer(setup, room.lesson.nodes[k].stated) or not alt.answer(
                setup, amount
            ):
                raise ValueError("Replaying a different input should change the result")
    return steps


def play(topic, strategy):
    room = TutorialClass(topic)
    teacher = Instructor(topic.lesson, strategy)
    while (view := room.receive()) is not None:
        action = teacher.choose(view)
        teacher.feedback(action, room.teach(action))
    return room


def replay(topic, strategy, export):
    room = play(topic, strategy)
    metrics = room.score()
    books = [practice(room, i) for i in range(len(topic.cases))]
    pages = [p for book in books for p in book]
    if (
        sum("feedback" in p for p in pages) != metrics["returned"]
        or sum("comparison" in p for p in pages) != metrics["contrast"]
    ):
        raise ValueError("Workbook and score disagree")
    metrics["calculations"] = len(pages) + metrics["contrast"]
    if export:
        choices = [
            None if a is None else {"type": type(a).__name__, **asdict(a)}
            for a in room.actions
        ]
        row = {
            "unit": topic.unit,
            "policy": strategy,
            "choices": choices,
            "receipts": room.log,
            "books": books,
            "scores": metrics,
        }
        export.write(json.dumps(row, ensure_ascii=False) + "\n")
    return metrics


def study(source, bank, out, limit=None, export=False):
    if limit is not None and limit < 1:
        raise ValueError("Use a positive question limit")
    out.mkdir(parents=True, exist_ok=True)
    test = [t for t in topics(source, bank) if t.bank][:limit]
    rows = []
    totals = {name: Counter() for name in STRATEGIES}
    with ExitStack() as stack:
        stream = (
            stack.enter_context(
                gzip.open(out / "T2_tutorials.jsonl.gz", "wt", encoding="utf-8")
            )
            if export
            else None
        )
        for n, topic in enumerate(test, 1):
            row = {
                "unit": topic.unit,
                "position": n,
                "records": topic.records,
                "cases": len(topic.cases),
                "rounds": max((len(c.steps) for c in topic.cases), default=0),
                "status": "eligible"
                if topic.cases
                else (
                    "no_verified_dependency"
                    if not topic.lesson.linked
                    else "no_readable_dialogue"
                ),
            }
            rows.append(row)
            if topic.cases:
                for name in STRATEGIES:
                    metrics = replay(topic, name, stream)
                    totals[name].update(metrics)
                    row.update({f"{name}_{k}": v for k, v in metrics.items()})
            if n % 10 == 0:
                print("completed", n, flush=True)
    with (out / "T2_tutorials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    question_counts = {
        "questions": len(rows),
        "eligible": sum(bool(t.cases) for t in test),
        "multi_case": sum(len(t.cases) > 1 for t in test),
        "records": sum(t.records for t in test),
        "cases": sum(len(t.cases) for t in test),
        "rounds": sum(row["rounds"] for row in rows),
        "exchanges": sum(len(c.steps) for t in test for c in t.cases),
    }
    report = {"population": question_counts, "policies": totals}
    (out / "T2_tutorials.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(question_counts)
    for name, v in totals.items():
        print(
            name,
            v["personal_final"],
            v["final"],
            v["revised_final"],
            v["returned"],
            v["invalid"],
        )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("bank", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--limit", type=int)
    cli.add_argument(
        "--export",
        action="store_true",
        help="Include private workbooks, traces and solutions",
    )
    study(**vars(cli.parse_args()))
