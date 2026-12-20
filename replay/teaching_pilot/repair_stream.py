"""MathDial-native exercise streams. Only equations and observed revisions are used."""

import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from construct_audit.signals import sha

from .branch_tutor import read_turns
from .calculations import (
    Calculation,
    Slot,
    canonical,
    equations,
    leaves,
    replace,
)


@dataclass(frozen=True)
class Transcript:
    problem: str
    unit: str
    draft: str
    answer: str
    turns: tuple
    bank: bool
    number: int


def transcripts(source, bank=None):
    selected = set()
    if bank:
        with Path(bank).open(encoding="utf-8") as bf:
            for line in bf:
                item = json.loads(line)
                public = item["public"]
                selected.add(
                    (item["unit"], sha(public["question"]), sha(public["student_work"]))
                )
    reader = gzip.open if Path(source).suffix == ".gz" else open
    with reader(source, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if "problem_text" not in r:
                r = {
                    "problem_text": r["question"],
                    "student_answer": r["student_incorrect_solution"],
                    "correct_answer": r["ground_truth"],
                    "remediation_reference": r.get("conversation", ""),
                }
            problem = r["problem_text"]
            unit = sha(" ".join(problem.casefold().split()))
            draft = r["student_answer"]
            yield Transcript(
                problem,
                unit,
                draft,
                r["correct_answer"],
                read_turns(r["remediation_reference"]),
                (unit, sha(problem), sha(draft)) in selected,
                i,
            )


@dataclass(frozen=True)
class Entry:
    step: int
    at: tuple
    calc: Calculation
    kind: str
    carried: tuple


def classify(node, calc, actual):
    if canonical(node.tree) == canonical(actual):
        return "reuse" if calc.accurate else "recompute"
    if Counter(leaves(actual)) == Counter(leaves(node.tree)):
        return "rebuild"
    return None


def match(lesson, calc, at, history, *, alternatives=None):
    """Resolve the current expression against earlier submissions only.
    Prefer exact structure. Never guess when more than one step qualifies."""
    normal = lesson.run()
    options = defaultdict(list)
    for k, node in enumerate(lesson.nodes):
        deps = lesson.parents[k]
        choices = {j: {normal[j]: None} for j in deps}
        for j in deps:
            if alternatives is not None:
                choices[j].update(alternatives.get(j, {}))
            elif j in history:
                choices[j][history[j].calc.stated] = history[j]
        observed = [tuple(choices[j]) for j in deps]
        for values in product(*observed):
            template = replace(
                node.tree, {Slot(j): v for j, v in zip(deps, values, strict=True)}
            )
            if Counter(leaves(template)) != Counter(leaves(calc.tree)):
                continue
            changed = tuple(
                j for j, v in zip(deps, values, strict=True) if v != normal[j]
            )
            if any(
                values.count(v) > 1 or list(leaves(template)).count(v) > 1
                for v in values
            ):
                continue
            kind = classify(
                node,
                calc,
                replace(calc.tree, dict(zip(values, map(Slot, deps), strict=True))),
            )
            if kind is None:
                continue
            priority = (kind == "rebuild", bool(changed))
            sources = tuple(
                (j, choices[j][v].at)
                for j, v in zip(deps, values, strict=True)
                if j in changed
            )
            if kind == "reuse" and changed:
                kind = "carry"
            options[priority].append(Entry(k, at, calc, kind, sources))
    if not options:
        return None
    chosen = options[min(options)]
    return chosen[0] if len(chosen) == 1 else None


def stream(record, lesson):
    history = {}
    for t, text in enumerate([record.draft] + [reply for _, reply in record.turns]):
        events = []
        for n, eq in enumerate(equations(text)):
            e = match(lesson, eq, (t, n), history)
            if e is not None:
                history[e.step] = e
                events.append(e)
        yield tuple(events)
