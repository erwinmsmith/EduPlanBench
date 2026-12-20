"""Generate a private chronological task pack and evaluate the resulting practice material."""

import argparse
import csv
import gzip
import json
from contextlib import ExitStack
from pathlib import Path

from .automatic_study import export_task
from .calculations import compile_lesson
from .lesson_return import MARKS, ReturnRoom, ReturnTutor
from .linked_practice import ancestors
from .quantity_return import exchanges
from .repair_stream import Transcript, transcripts


def stream_tasks(path):
    """Only the environment loads the private exchanges."""
    with (
        gzip.open(path / "T2_instructor.jsonl.gz", "rt", encoding="utf8") as head,
        gzip.open(path / "T2_exchanges.jsonl.gz", "rt", encoding="utf8") as turns,
    ):
        for a, b in zip(head, turns, strict=True):
            h = json.loads(a)
            r = json.loads(b)
            if h["record"] != r["record"] or h["turns"] != len(r["turns"]):
                raise ValueError("Question and exchanges disagree")
            rec = Transcript(
                h["question"],
                h["unit"],
                h["draft"],
                h["solution"],
                tuple(r["turns"]),
                h["bank"],
                h["record"],
            )
            yield h, ReturnRoom(rec, compile_lesson(rec.problem, rec.answer))


def play(record, lesson, mode):
    teacher = ReturnTutor(lesson, record.problem, record.draft, mode)
    room = ReturnRoom(record, lesson)
    while (view := room.receive()) is not None:
        room.teach(teacher.choose(view))
    return room


def scope(rec, c):
    if not rec.turns:
        status = "no_dialogue"
    elif c.final < 0:
        status = "no_final"
    elif not c.linked:
        status = "no_dependency"
    else:
        status = "eligible"
    keys = set(ancestors(c))
    events = (
        [e for row in exchanges(rec, c) for e in row if e.step in keys]
        if status == "eligible"
        else []
    )
    earlier = [e for e in events if e.step != c.final]
    confirmed = any(
        x.at[0] < y.at[0] and x.step in c.parents[y.step] and y.basis == "math"
        for x in earlier
        for y in events
    )
    return {
        "status": status,
        "turns": len(rec.turns),
        "upstream": int(bool(earlier)),
        "linked_turns": int(confirmed),
        "verbal": sum(e.calc.tree is None for e in earlier),
        "alternative": sum(e.basis == "alternative" for e in earlier),
        "guided": sum(e.kind == "guided" for e in earlier),
        "actual_carry": int(
            any(
                x.at[0] < y.at[0] and (x.step, x.at) in y.carried and y.kind == "carry"
                for x in earlier
                for y in events
            )
        ),
    }


def study(source, out, bank=None, limit=None, export=False, build_only=False):
    if limit is not None and limit < 1:
        raise ValueError("Empty study")
    out.mkdir(exist_ok=True, parents=True)
    problems = {}
    with ExitStack() as stack:
        f = stack.enter_context((out / "T2_returns.csv").open("w", newline=""))
        if export or build_only:
            files = [
                stack.enter_context(gzip.open(out / name, "wt", encoding="utf8"))
                for name in ("T2_instructor.jsonl.gz", "T2_exchanges.jsonl.gz")
            ]
        writer = None
        for rec in transcripts(source, bank):
            if rec.unit not in problems:
                if limit is not None and len(problems) >= limit:
                    continue
                problems[rec.unit] = len(problems)
            c = compile_lesson(rec.problem, rec.answer)
            row = dict(
                problem=problems[rec.unit],
                record=rec.number,
                bank=int(rec.bank),
                **scope(rec, c),
            )
            ok = row["status"] == "eligible"
            if (export or build_only) and ok:
                export_task(files, rec, c, problems[rec.unit], include_prompts=True)
            if not build_only:
                for mode in ("history", "current", "numbers", "fixed"):
                    result = (
                        play(rec, c, mode).score()
                        if ok
                        else dict.fromkeys(
                            ("chain", "changed_final", "invalid", *MARKS), ""
                        )
                    )
                    row.update({mode + "_" + k: v for k, v in result.items()})
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--export", action="store_true")
    p.add_argument("--build-only", action="store_true")
    study(**vars(p.parse_args()))
