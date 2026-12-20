"""Teach from the learner's own work or prepare an independent recheck."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from .fading import evidence, materials, opening

MODES = ("model", "check", "justify", "transfer", "reuse", "contrast")


def goals(case):
    """Fix the initial review agenda before reading the tutor log."""
    return tuple(k for k, v in enumerate(opening(case)) if v != "clear")


def parents(case):
    """Nearest disputed prerequisites, including paths through unchanged steps."""
    agenda = set(goals(case))
    upstream = {}
    answer = {}
    for k, (title, _, *args) in enumerate(case["steps"]):
        incoming = frozenset().union(*(upstream[x] for x in args if isinstance(x, str)))
        if k in agenda:
            answer[k] = incoming
            upstream[title] = frozenset({k})
        else:
            upstream[title] = incoming
    return answer


def annotations(data):
    labels = json.loads(Path(__file__).with_name("explanations.json").read_text())
    if set(labels) != {c["unit"] for _, _, _, c, _, _ in data}:
        raise ValueError("Different exercise inventory")
    result = {(j, i): [set() for _ in s.turns] for j, i, s, *_ in data}
    for j, i, s, c, _, _ in data:
        if i:
            continue
        for student, date, *steps in labels[c["unit"]]:
            if (
                (j, student) not in result
                or not 0 <= date < len(result[j, student])
                or not steps
            ):
                raise ValueError("Unknown answer")
            for k in steps:
                source = result[j, student][date]
                if k in source or not 0 <= k < len(c["steps"]):
                    raise ValueError("Invalid explanation")
                source.add(k)
    return result


@dataclass
class Work:
    status: str
    supplied: bool = False
    current: set = field(default_factory=set)
    examples: set = field(default_factory=set)

    def observe(self, t, shown, change, reason):
        self.supplied |= shown
        if change != "keep":
            self.status = change
            if change != "clear":
                self.current.clear()
        if reason and self.status == "clear" and not self.supplied:
            self.current.add(t)
            self.examples.add(t)

    def target(self):
        if self.status == "clear":
            if self.current:
                return "reuse", frozenset(self.current)
            return ("transfer" if self.supplied else "justify"), frozenset()
        if self.status in ("model", "check") and self.examples:
            return "contrast", frozenset(self.examples)
        return ("justify" if self.status == "explain" else self.status), frozenset()


def targets(case, spec, row, i, authored, rubric):
    events = evidence(case, spec, row, i, rubric)
    notes = [Work(x) for x in opening(case)]
    for t, ((shown, edits), examples) in enumerate(zip(events, authored, strict=True)):
        changes = dict(edits)
        for k, note in enumerate(notes):
            note.observe(t, k in shown, changes.get(k, "keep"), k in examples)
            if k in examples and note.status != "clear":
                raise ValueError("Source conflicts with current work")
    return {k: notes[k].target() for k in goals(case)}


class CaseFile:
    """The latest exchange is open. Consult an earlier question to see its
    archived response. Commit the lesson in dependency order with no live grade.
    All dates are addressable even without a lookup. Guesses get the same rubric.
    """

    def __init__(self, session, case, row, expected):
        self._s = session
        self._case = case
        self._guide = materials(case, row)
        self._expected = expected
        self._parents = parents(case)
        if (
            not session.turns
            or not self._parents
            or set(expected) != set(self._parents)
        ):
            raise ValueError("Empty or inconsistent case")
        self._opened = {len(session.turns) - 1}
        self._assigned = {}

    def observe(self):
        if len(self._assigned) == len(self._parents):
            return None
        return {
            "question": self._s.question,
            "draft": self._s.draft,
            "graph": deepcopy(self._case["steps"]),
            "initial": opening(self._case),
            "index": tuple(
                (q, r if t in self._opened else None)
                for t, (q, r) in enumerate(self._s.turns)
            ),
            "ready": {
                k: self.available(k)
                for k, v in self._parents.items()
                if k not in self._assigned and v <= self._assigned.keys()
            },
        }

    def available(self, k):
        """Which learner explanations were actually placed in the new worksheet?"""
        return tuple(
            (j, self._assigned[j][1])
            for j in sorted(self._parents[k])
            if j in self._assigned and self._assigned[j][0] == "reuse"
        )

    def read(self, date):
        if self.observe() is None:
            raise RuntimeError("Closed")
        if (
            type(date) is not int
            or date in self._opened
            or not 0 <= date < len(self._s.turns)
        ):
            raise ValueError("Unknown or open reply")
        self._opened.add(date)
        return self._s.turns[date]

    def assign(self, k, activity, date=-1):
        if (
            k in self._assigned
            or k not in self._parents
            or not self._parents[k] <= self._assigned.keys()
        ):
            raise ValueError("Check worksheet order")
        if activity not in MODES or type(date) is not int:
            raise ValueError("Invalid assignment")
        if activity in ("reuse", "contrast"):
            if not 0 <= date < len(self._s.turns):
                raise ValueError("Missing source")
        elif date != -1:
            raise ValueError("Unexpected source")
        self._assigned[k] = (activity, date)

    def worksheet(self):
        """Render only at closing so a guessed quotation cannot be used as a free lookup."""
        if self.observe() is not None:
            raise RuntimeError("Unfinished lesson")
        activities = []
        for k, (kind, t) in self._assigned.items():
            title = self._case["steps"][k][0]
            text = self._guide.get(("explain" if kind == "justify" else kind, title))
            if kind == "reuse":
                text = f"Explain your earlier reasoning for {title}. Check the relationship before using it again."
            if kind == "contrast":
                text = f"Compare this earlier work on {title} with your current answer. Find where your method changed."
            inputs = []
            used = dict(self.available(k))
            for j in sorted(self._parents[k]):
                concept = self._case["steps"][j][0]
                if j in used:
                    inputs.append(
                        (
                            f"Use your reasoning for {concept} as an input to {title}.",
                            self._s.turns[used[j]][1],
                        )
                    )
                else:
                    inputs.append(
                        (
                            f"First work out {concept} independently.",
                            self._guide["transfer", concept],
                        )
                    )
            activities.append(
                (title, inputs, text, None if t < 0 else self._s.turns[t][1])
            )
        return activities

    def score(self):
        if self.observe() is not None:
            raise RuntimeError("No live grade")
        return grade(self._assigned, self._expected, self._parents)


def grade(plan, expected, links):
    """Score choices alone, source support and reuse in later exercises separately."""
    result = {}
    for k, (goal, sources) in expected.items():
        kind, t = plan[k]
        right = kind == goal
        supported = right and (not sources or t in sources)
        result[k] = {
            "goal": goal,
            "choice": kind,
            "correct": int(right),
            "grounded": int(supported),
            "examples": int(bool(sources)),
            "valid_example": int(supported and bool(sources)),
            "wrong_source": int(kind in ("reuse", "contrast") and not supported),
            "links": len(links[k]),
            "opportunities": sum(expected[a][0] == "reuse" for a in links[k]),
            "carried": sum(
                plan[a][0] == "reuse"
                and expected[a][0] == "reuse"
                and plan[a][1] in expected[a][1]
                and supported
                for a in links[k]
            ),
            "stale": sum(
                plan[a][0] == "reuse"
                and (expected[a][0] != "reuse" or plan[a][1] not in expected[a][1])
                for a in links[k]
            ),
        }
    return result
