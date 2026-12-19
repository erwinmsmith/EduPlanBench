"""One teacher, isolated history, public discussion actions and a sealed paper."""

from collections import Counter
from dataclasses import dataclass

from ..unitreview.core import TOPIC
from .core import Graph
from .plan import Planner


@dataclass(frozen=True)
class Move:
    case: int
    focus: str
    kind: str
    premises: tuple
    application: int | None
    bridge: str | None
    question: str


@dataclass(frozen=True)
class Result:
    move: Move
    mark: int
    activity: str
    lecture: str | None
    video: str | None


def prompt(request, tags, guide, case, kind, rule):
    tag = tags[case - 1]
    code = guide["mapping"][request.module.course][tag["item"]]
    bridge = None
    if rule:
        bridge = rule.prompt
        if kind == "trace":
            bridge = (
                "回查第"
                + str(case)
                + "题的先修步骤，再回到第"
                + str(rule.child)
                + "题。"
                + bridge
            )
    return Move(
        case,
        tag["cue"],
        kind,
        rule.parents if rule else (),
        rule.child if rule else None,
        bridge,
        guide["prompts"][code],
    )


class Teacher:
    """A planner factory takes a request and retrieved earlier evidence only."""

    def __init__(self, tags, guide, factory, method, *, last_only=False):
        self.tags = tags
        self.guide = guide
        self.factory = factory
        self.method = method
        self.last_only = last_only
        self.old = {}

    def receive(self, block):
        if self.last_only:
            self.old.clear()
        self.old.update((i + 1, y) for i, y in block.marks)

    def open(self, request):
        old = tuple((i, self.old[i]) for i in request.past if i in self.old)
        self.policy = self.factory(request, old)
        self.state = Planner.start
        self.choose = self.policy.decision(self.method)
        self.request = request

    def propose(self):
        j = self.choose(self.state)
        graph = self.policy.graph
        kind, rule = graph.bridge(*self.state, j)
        return prompt(self.request, self.tags, self.guide, graph.ids[j], kind, rule)

    def observe(self, result):
        j = self.request.cases.index(result.move.case)
        self.state = Planner.advance(self.state, j, result.mark)


def replay(task, teacher, book, tags, guide, mode="thread"):
    req = task.request
    if (
        len(set(req.cases)) != len(req.cases)
        or set(req.cases) & set(req.past)
        or not set(task.marks) <= {0, 1}
    ):
        raise ValueError("Bad paper")
    if set(dict(task.old)) != set(req.past):
        raise ValueError("Missing history")
    for block in task.history:
        teacher.receive(block)
    teacher.open(req)
    truth = dict(zip(req.cases, task.marks, strict=True))
    graph = Graph(req, task.old, mode)
    state = Planner.start
    log = []
    while truth:
        move = teacher.propose()
        if move.case not in truth:
            raise ValueError("Unknown or repeated question")
        j = req.cases.index(move.case)
        # Accept a plain explanation, or any applicable derivation. A teacher
        # with fewer notes may quite legitimately elect to introduce a topic.
        legal = [prompt(req, tags, guide, move.case, "introduce", None)]
        p, f, focus = state
        for mask, r in graph.forward[j]:
            if mask & p == mask and (not focus or mode != "thread" or mask & focus):
                legal.append(prompt(req, tags, guide, move.case, "apply", r))
        for r in req.module.rules:
            if move.case not in r.parents or r.child not in req.cases:
                continue
            if (f if mode == "all" else focus & f) & (1 << req.cases.index(r.child)):
                legal.append(prompt(req, tags, guide, move.case, "trace", r))
        for r in getattr(req.module, "contrasts", ()):
            if (
                r.parents == (move.case,)
                and r.child in req.cases
                and (f if mode == "all" else focus & f)
                & (1 << req.cases.index(r.child))
            ):
                legal.append(prompt(req, tags, guide, move.case, "contrast", r))
        if move not in legal:
            raise ValueError("Unsupported derivation or prompt")
        y = truth.pop(move.case)
        i = move.case - 1
        code = guide["mapping"][req.module.course][tags[i]["item"]]
        result = Result(
            move,
            y,
            "explain" if y else "repair",
            None if y else code,
            None if y else book.media[i][TOPIC][0],
        )
        teacher.observe(result)
        log.append(result)
        state = Planner.advance(state, j, y)
    return tuple(log)


def stats(log):
    return Counter(
        tasks=1,
        items=len(log),
        correct=sum(x.mark for x in log),
        repaired=sum(x.activity == "repair" for x in log),
        introductions=sum(x.move.kind == "introduce" for x in log),
        applications=sum(x.move.kind == "apply" for x in log),
        probes=sum(x.move.kind == "trace" for x in log),
        supported=sum(x.mark for x in log if x.move.kind != "introduce"),
        applied_right=sum(x.mark for x in log if x.move.kind == "apply"),
        traced_right=sum(x.mark for x in log if x.move.kind == "trace"),
        joined=sum(
            x.mark for x in log if x.move.kind == "apply" and len(x.move.premises) > 1
        ),
    )
