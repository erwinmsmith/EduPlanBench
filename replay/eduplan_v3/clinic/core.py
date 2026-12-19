"""One attempt at each oral question, followed by its worked explanation."""

import json
from dataclasses import dataclass
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path

from ..goals.core import curriculum, neighborhood
from ..unitreview.core import TOPIC


@dataclass(frozen=True)
class Case:
    item: int
    sources: tuple
    earlier: tuple
    packet: tuple
    prompts: tuple


REPAIR = ("bridge", "narrow", "return")


@lru_cache(None)
def syllabus(req, condition="file", *, waves=()):
    """Build the same evidence packets and teaching objectives for every paper."""
    if condition not in ("file", "direct", "local", "single", *REPAIR):
        raise ValueError(condition)
    if condition == "return":
        if len(waves) != len(req.cases) or len(set(waves)) < 2:
            raise ValueError(
                "Need a return assignment for every case and multiple returns"
            )
        blocks = dict(zip(req.cases, waves, strict=True))
    goals = curriculum(req)
    ids = set(req.cases)
    if not ids or ids.intersection(req.past) or len(ids) != len(req.cases):
        raise ValueError("Invalid agenda")
    rules = {j: tuple(r for r in req.module.rules if r.child == j) for j in ids}
    if not all(rules.values()):
        raise ValueError("Missing prompts")
    inputs = {j: {i for r in rs for i in r.parents} for j, rs in rules.items()}
    current = {j: v & ids for j, v in inputs.items()}
    older = {j: v - ids for j, v in inputs.items()}
    upstream = {}
    roots = {}
    for j in TopologicalSorter(current).static_order():
        upstream[j] = current[j].union(*(upstream[i] for i in current[j]))
        roots[j] = older[j].union(*(roots[i] for i in current[j]))
    result = []
    for j in req.cases:
        packet = set(
            neighborhood(goals, j, "single" if condition == "single" else "direct")
        )
        if condition == "return":
            packet = {k for k in ids if blocks[k] == blocks[j]}
        if condition in REPAIR:
            packet.update(upstream[j])
        if condition in ("file", "bridge"):
            # Only a direct citation opens an earlier file. Newly exposed marks
            # do not recursively open the files cited in those other cases.
            packet.update(k for k in ids if roots[k] & older[j])
        result.append(
            Case(
                j,
                tuple(sorted(current[j] if condition == "local" else upstream[j])),
                tuple(sorted(older[j])),
                tuple(sorted(packet)),
                tuple(dict.fromkeys(r.prompt for r in rules[j])),
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class Question:
    kind: str
    evidence: tuple
    prompt: tuple
    prelude: tuple = ()


@dataclass(frozen=True)
class Explanation:
    case: int
    cue: str
    lecture: str
    video: str
    prompts: tuple
    corrections: tuple
    worked_example: str


@dataclass(frozen=True)
class Step:
    case: int
    opened: tuple
    question: Question
    solution: Explanation
    sources: tuple
    required: tuple
    already_worked: tuple
    met: bool


def diagnosis(c, marks):
    return not marks[c.item] or any(not marks[i] for i in c.earlier)


def required(c, marks, repair):
    if not marks[c.item]:
        return ()
    missing = tuple(i for i in c.sources if not marks[i]) if repair else ()
    if missing or diagnosis(c, marks):
        return missing
    return c.sources


@lru_cache(None)
def examples():
    return json.loads(Path(__file__).with_name("examples.json").read_text())


def worked_text(tag):
    text = tag.get("worked_example") or examples().get(tag["cue"])
    if not text:
        raise ValueError("Missing worked example")
    return text


def ask(c, marks, worked, tags, repair=False):
    """No source solution is included in a diagnostic prompt."""
    cue = tags[c.item - 1]["cue"]
    if repair and marks[c.item] and any(not marks[i] for i in (*c.earlier, *c.sources)):
        needed = required(c, marks, True)
        prior = tuple((i, tags[i - 1]["cue"]) for i in c.earlier if not marks[i])
        evidence = tuple((i, marks[i]) for i in (*c.earlier, *c.sources))
        # Revisit the earlier errors before elicitation, while withholding other
        # worked examples. Previously missed current sources require actual steps.
        prelude = tuple(
            f"先回看「{title}」。{worked_text(tags[i - 1])}" for i, title in prior
        )
        if set(c.sources) & worked == set(needed):
            cues = "、".join(
                tags[i - 1]["cue"] for i in (*needed, *(j for j, _ in prior))
            )
            return Question(
                "reconstruct",
                evidence,
                (
                    f"用刚才回顾的「{cues}」重新说明「{cue}」。哪些步骤可以沿用，哪里需要新的推理？",
                ),
                prelude,
            )
        return Question(
            "guided", evidence, (f"对照已给的提示，逐步解释「{cue}」的解法。",), prelude
        )
    if diagnosis(c, marks):
        kind = "diagnose" if worked.isdisjoint(c.sources) else "guided"
        return Question(
            kind,
            tuple((i, marks[i]) for i in (*c.earlier, c.item)),
            (f"请复述你做「{cue}」时的推理。你从哪里开始，哪一步最需要核对？",),
        )
    if worked.issuperset(c.sources):
        return Question(
            "transfer",
            tuple((i, marks[i]) for i in (*c.earlier, *c.sources)),
            c.prompts,
        )
    return Question(
        "standalone",
        ((c.item, marks[c.item]),),
        (f"先独立说明「{cue}」的解法和工作量。",),
    )


def explain(c, marks, book, tags, spec, course):
    def materials(i):
        tag = tags[i - 1]
        code = spec["mapping"][course][tag["item"]]
        return tag["cue"], code, book.media[i - 1][TOPIC][0], spec["prompts"][code]

    title, code, video, question = materials(c.item)
    corrections = tuple(
        (i, *materials(i)) for i in (*c.earlier, c.item) if not marks[i]
    )
    return Explanation(
        c.item,
        title,
        code,
        video,
        tuple(dict.fromkeys((question, *c.prompts))),
        corrections,
        worked_text(tags[c.item - 1]),
    )


class Teacher:
    """A policy chooses a case. All comparison methods share the same lesson writer."""

    def __init__(self, plan, book, tags, spec, *, recent=False):
        self.plan, self.book, self.tags, self.spec = plan, book, tags, spec
        self.notes = {}
        self.latest = {}
        self.worked = set()
        self.recent = recent

    def receive(self, block):
        self.latest = {j + 1: y for j, y in block.marks}
        self.notes.update(self.latest)

    def open(self, req, menu, repair=False):
        self.repair = repair
        self.req = req
        self.menu = {c.item: c for c in menu}
        view = self.latest if self.recent else self.notes
        self.node = self.plan(req, tuple((i, view[i]) for i in req.past if i in view))

    def choose(self):
        return self.req.cases[self.node.item]

    def question(self, i, packet):
        self.notes.update(packet)
        failed = sum(1 << self.req.cases.index(j) for j, y in packet if not y)
        self.node = self.node.children[failed]
        return ask(self.menu[i], self.notes, self.worked, self.tags, self.repair)

    def solution(self, i):
        self.worked.add(i)
        return explain(
            self.menu[i],
            self.notes,
            self.book,
            self.tags,
            self.spec,
            self.req.module.course,
        )


def replay(t, agent, condition, book, tags, spec):
    req = t.request
    marks = dict(t.old)
    if (
        set(marks) != set(req.past)
        or len(marks) != len(t.old)
        or not set(marks.values()) <= {0, 1}
        or not set(t.marks) <= {0, 1}
        or any(i + 1 in req.cases for b in t.history for i, _ in b.marks)
    ):
        raise ValueError("Invalid archive")
    menu = syllabus(req, condition, waves=t.waves if condition == "return" else ())
    lookup = {c.item: c for c in menu}
    hidden = dict(zip(req.cases, t.marks, strict=True))
    for block in t.history:
        agent.receive(block)
    repair = condition in REPAIR
    agent.open(req, menu, repair)
    log = []
    worked = set()
    for _ in menu:
        i = agent.choose()
        if i not in lookup or i in worked:
            raise ValueError("Repeated or unknown case")
        c = lookup[i]
        packet = tuple((j, hidden.pop(j)) for j in c.packet if j in hidden)
        marks.update(packet)
        q = agent.question(i, packet)
        if q != ask(c, marks, worked, tags, repair):
            raise ValueError("Unsupported question")
        before = tuple(j for j in c.sources if j in worked)
        needed = required(c, marks, repair)
        ok = before == needed
        sol = agent.solution(i)
        if sol != explain(c, marks, book, tags, spec, req.module.course):
            raise ValueError("Missing worked explanation")
        log.append(Step(i, packet, q, sol, c.sources, needed, before, ok))
        worked.add(i)
    if hidden:
        raise RuntimeError("Unseen cases")
    return tuple(log)
