"""Stream native MathDial records into linked exercises, reporting every exclusion."""

import argparse
import csv
import gzip
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .automatic_tutor import Tutor
from .calculations import compile_lesson, render
from .linked_practice import LessonRoom, ancestors
from .repair_stream import Transcript, stream, transcripts


def coverage(record, c):
    counts = Counter()
    steps = set(ancestors(c))
    seen = set()
    kinds = set()
    early = set()
    carry = False
    for t, row in enumerate(stream(record, c)):
        latest = set()
        for e in row:
            if e.step not in steps:
                continue
            latest.add(e.step)
            kinds.add(e.kind)
            if t and set(c.parents[e.step]) & seen:
                carry = True
        if latest:
            early.add(t)
        seen.update(latest)
        counts["events"] += len(row)
    if not record.turns:
        status = "no_dialogue"
    elif c.final < 0:
        status = "no_final"
    elif not c.linked:
        status = "no_dependency"
    elif not (seen - {c.final}):
        status = "no_earlier_work"
    else:
        status = "anchored"
    return {
        "status": status,
        "turns": len(record.turns),
        "steps": len(c.nodes),
        "final": int(c.final >= 0),
        "linked": int(c.linked),
        "evidence": counts["events"],
        "stages": len(early),
        "cross_turn": int(carry),
        "repair": int(bool(kinds - {"reuse"})),
        "carried": int("carry" in kinds),
        "student_steps": len(seen),
    }


def play(record, lesson, policy):
    teacher = Tutor(lesson, record.draft, policy)
    room = LessonRoom(record, lesson)
    while (view := room.receive()) is not None:
        room.teach(teacher.choose(view))
    return room


def export_task(files, rec, lesson, problem, *, include_prompts=False):
    steps = [
        {
            "step": i + 1,
            "expression": render(node.tree),
            "parents": [p + 1 for p in lesson.parents[i]],
            "result": str(node.stated),
        }
        for i, node in enumerate(lesson.nodes)
    ]
    header = {
        "record": rec.number,
        "problem": problem,
        "bank": rec.bank,
        "unit": rec.unit,
        "question": rec.problem,
        "draft": rec.draft,
        "solution": rec.answer,
        "steps": steps,
        "turns": len(rec.turns),
    }
    replies = {"record": rec.number, "submissions": [reply for _, reply in rec.turns]}
    if include_prompts:
        replies = {"record": rec.number, "turns": rec.turns}
    for f, r in zip(files, (header, replies), strict=True):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tasks(out):
    """Environment-side reader. Hand the instructor only the header and receive() views."""
    with (
        gzip.open(out / "T2_instructor.jsonl.gz", "rt", encoding="utf-8") as public,
        gzip.open(out / "T2_submissions.jsonl.gz", "rt", encoding="utf-8") as private,
    ):
        for a, b in zip(public, private, strict=True):
            h = json.loads(a)
            r = json.loads(b)
            if h["record"] != r["record"] or h["turns"] != len(r["submissions"]):
                raise ValueError("Mismatched task files")
            rec = Transcript(
                h["question"],
                h["unit"],
                h["draft"],
                h["solution"],
                tuple(("", s) for s in r["submissions"]),
                h["bank"],
                h["record"],
            )
            yield h, LessonRoom(rec, compile_lesson(rec.problem, rec.answer))


def study(source, bank, out, limit=None, export=False, build_only=False):
    if limit is not None and limit < 1:
        raise ValueError("Empty study")
    out.mkdir(exist_ok=True, parents=True)
    problems = {}
    modes = [] if build_only else ["history", "current", "numbers", "fixed"]
    fields = [
        "paired",
        "has_pair",
        "later_pair",
        "paired_issue",
        "open_steps",
        "chain",
        "repair_chain",
        "changed_final",
        "reaches_final",
        "applications",
        "repaired",
        "invalid",
    ]
    with ExitStack() as stack:
        f = stack.enter_context((out / "T2_automatic.csv").open("w", newline=""))
        if export or build_only:
            files = [
                stack.enter_context(gzip.open(out / name, "wt", encoding="utf-8"))
                for name in ("T2_instructor.jsonl.gz", "T2_submissions.jsonl.gz")
            ]
        writer = None
        for rec in transcripts(source, bank):
            if rec.unit not in problems:
                if limit is not None and len(problems) >= limit:
                    continue
                problems[rec.unit] = len(problems)
            c = compile_lesson(rec.problem, rec.answer)
            if c.run() != tuple(node.stated for node in c.nodes):
                raise ArithmeticError("Inconsistent dependencies")
            row = dict(
                problem=problems[rec.unit],
                record=rec.number,
                bank=int(rec.bank),
                **coverage(rec, c),
            )
            if (export or build_only) and c.linked and rec.turns:
                export_task(files, rec, c, problems[rec.unit])
            for mode in modes:
                scores = (
                    play(rec, c, mode).score()
                    if c.linked and rec.turns
                    else dict.fromkeys(fields, "")
                )
                row.update({mode + "_" + k: scores[k] for k in fields})
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--export",
        action="store_true",
        help="Save instructor material and held-back submissions separately",
    )
    p.add_argument(
        "--build-only",
        action="store_true",
        help="Export tasks and coverage only, skipping all policies",
    )
    p.add_argument("--bank", type=Path)
    p.add_argument("--limit", type=int)
    study(**vars(p.parse_args()))
