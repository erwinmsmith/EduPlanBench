"""A course consultation. Opening a dossier and delivering a lesson are distinct."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from ..unitreview.core import TOPIC


@dataclass(frozen=True)
class Goal:
    current: tuple
    prior: tuple
    prompts: tuple


@lru_cache(None)
def curriculum(request):
    """One goal per set of current materials, independent of any grades."""
    current = set(request.cases)
    groups = defaultdict(list)
    for r in (*request.module.rules, *request.module.contrasts):
        items = {r.child, *r.parents}
        if r.child not in current or not items <= current.union(request.past):
            raise ValueError("Goal refers to an absent case")
        groups[tuple(sorted(items & current))].append(r)
    if set().union(*groups) != current:
        raise ValueError("Orphan case")
    return tuple(
        Goal(
            ids,
            tuple(sorted({p for r in rules for p in r.parents if p not in current})),
            tuple(dict.fromkeys(r.prompt for r in rules)),
        )
        for ids, rules in sorted(groups.items())
    )


def neighborhood(goals, case, mode):
    if mode == "single":
        return (case,)
    if mode != "direct":
        raise ValueError(mode)
    return tuple(sorted({i for g in goals if case in g.current for i in g.current}))


@dataclass(frozen=True)
class Lesson:
    current: tuple
    prior: tuple
    route: str
    anchors: tuple
    corrections: tuple
    prompts: tuple


def teach(g, marks, book, tags, spec, course):
    """Build the actual targeted discussion from the two sources of evidence."""
    keys = (*g.prior, *g.current)
    correct = tuple((i, tags[i - 1]["cue"]) for i in keys if marks[i])
    errors = []
    for i in keys:
        if not marks[i]:
            code = spec["mapping"][course][tags[i - 1]["item"]]
            errors.append(
                (
                    i,
                    tags[i - 1]["cue"],
                    code,
                    book.media[i - 1][TOPIC][0],
                    spec["prompts"][code],
                )
            )
    if not errors:
        route = "consolidate"
    elif not correct:
        route = "rebuild"
    elif all(marks[i] for i in g.current):
        route = "revisit"
    else:
        route = "contrast"
    return Lesson(g.current, g.prior, route, correct, tuple(errors), g.prompts)


@dataclass(frozen=True)
class Step:
    case: int
    revealed: tuple
    delivered: tuple


class Advisor:
    """A planning function receives only the request and allowed historical marks."""

    def __init__(self, plan, book, tags, spec, *, recent=False):
        self.plan, self.book, self.tags, self.spec = plan, book, tags, spec
        self.recent = recent
        self.notes = {}
        self.discussed = set()

    def receive(self, block):
        self.notes.update((i + 1, y) for i, y in block.marks)
        self.latest = {i + 1: y for i, y in block.marks}

    def open(self, request):
        self.request = request
        records = self.latest if self.recent else self.notes
        prior = tuple((i, records[i]) for i in request.past if i in records)
        self.node = self.plan(request, prior)
        self.pending = list(curriculum(request))

    def choose(self):
        return self.request.cases[self.node.item]

    def respond(self, case, feedback):
        self.notes.update(feedback)
        self.discussed.add(case)
        if self.node.children:
            failed = sum(1 << self.request.cases.index(i) for i, y in feedback if not y)
            self.node = self.node.children[failed]
        done = [g for g in self.pending if self.discussed.issuperset(g.current)]
        self.pending = [g for g in self.pending if g not in done]
        return tuple(
            teach(
                g,
                self.notes,
                self.book,
                self.tags,
                self.spec,
                self.request.module.course,
            )
            for g in done
        )


def replay(t, agent, mode, book, tags, spec):
    """The answer key stays here. Agents may inspect only the selected dossier."""
    req = t.request
    marks = dict(t.old)
    if (
        set(marks) != set(req.past)
        or set(req.past) & set(req.cases)
        or len(set(req.cases)) != len(req.cases)
        or not set(t.marks) <= {0, 1}
        or not set(marks.values()) <= {0, 1}
        or any(i + 1 in req.cases for b in t.history for i, _ in b.marks)
    ):
        raise ValueError("Invalid paper")
    hidden = dict(zip(req.cases, t.marks, strict=True))
    for block in t.history:
        agent.receive(block)
    agent.open(req)
    goals = curriculum(req)
    discussed = set()
    log = []
    for _ in req.cases:
        i = agent.choose()
        if i not in req.cases or i in discussed:
            raise ValueError("Unknown or repeated lesson")
        feedback = tuple(
            (j, hidden.pop(j)) for j in neighborhood(goals, i, mode) if j in hidden
        )
        marks.update(feedback)
        discussed.add(i)
        result = tuple(agent.respond(i, feedback))
        due = tuple(
            teach(g, marks, book, tags, spec, req.module.course)
            for g in goals
            if i in g.current and discussed.issuperset(g.current)
        )
        if set(due) != set(result) or len(due) != len(result):
            raise ValueError("Missing, premature or unsupported lesson")
        log.append(Step(i, feedback, result))
    if hidden or sum(len(x.delivered) for x in log) != len(goals):
        raise RuntimeError("Incomplete review")
    return tuple(log)


def cost(log):
    return sum(
        k for k, s in enumerate(log, 1) for lesson in s.delivered if lesson.corrections
    )
