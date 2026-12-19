"""Teaching strands. No unrevealed marks appear in an action or ledger."""

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from ..derivation.core import Graph, Rule
from ..derivation.session import Move, Result, prompt
from ..seminar.core import Lesson
from ..unitreview.core import TOPIC

HISTORY = 12  # wire code outside current indices 1..11


@dataclass(frozen=True)
class Synthesis(Lesson):
    comparisons: tuple = ()


@lru_cache(None)
def paired_request(req, course):
    """Require a specific prior comparison of both current inputs to an AND application."""
    m = req.module
    text = json.loads(Path(__file__).with_name("comparisons.json").read_text())[course]
    catalog = {frozenset((a, b)): q for a, b, q in text}
    pairs = {frozenset(set(r.parents) & set(req.cases)) for r in m.rules}
    comparisons = tuple(
        (i, j, catalog[frozenset((i, j))])
        for i in req.cases
        for j in req.cases
        if i != j and frozenset((i, j)) in pairs
    )
    return replace(
        req,
        module=Synthesis(m.name, m.course, m.past, m.rules, m.contrasts, comparisons),
    )


@dataclass(frozen=True)
class Ledger:
    passed: int = 0
    failed: int = 0
    pending: int = 0
    comparisons: frozenset = frozenset()

    def advance(self, j, source, y, loose=False, compare=False):
        if y not in (0, 1) or (self.passed | self.failed) & (1 << j):
            raise ValueError("Bad result")
        pending = self.pending
        if source not in (0, HISTORY):
            flag = 1 << (source - 1)
            if not pending & flag:
                raise ValueError("Closed question")
            pending ^= flag
        if source or not y or loose:
            pending |= 1 << j
        pairs = self.comparisons
        if compare and y:
            if source in (0, HISTORY) or not self.passed & (1 << (source - 1)):
                raise ValueError("Comparison needs a successful source")
            pairs = pairs | {(1 << j) | (1 << (source - 1))}
        return Ledger(
            self.passed | (y << j), self.failed | ((1 - y) << j), pending, pairs
        )


def options(g, state, j):
    """All permissible instructional purposes, including different AND prompts."""
    if not 0 <= j < g.n or (state.passed | state.failed) & (1 << j):
        return
    yield 0, "introduce", None
    paired = isinstance(g.request.module, Synthesis)
    if paired:
        for prev, target, text in g.request.module.comparisons:
            if target == g.ids[j]:
                i = g.ids.index(prev)
                if state.pending & state.passed & (1 << i):
                    yield i + 1, "compare", Rule((prev,), target, text)
    for mask, r in g.forward[j]:
        if paired and mask.bit_count() == 2 and mask not in state.comparisons:
            continue
        if mask & state.passed != mask:
            continue
        if not mask:
            yield HISTORY, "apply", r
        for i in range(g.n):
            if mask & state.pending & (1 << i):
                yield i + 1, "apply", r
    for i in range(g.n):
        if not state.pending & state.failed & (1 << i):
            continue
        for kind, edges in (("trace", g.backward), ("contrast", g.contrasts)):
            if j in edges[i]:
                yield i + 1, kind, edges[i][j]


@dataclass(frozen=True)
class Question:
    follows: int | None
    move: Move


def question(g, tags, spec, j, source, kind, rule):
    primary = None if source in (0, HISTORY) else g.ids[source - 1]
    return Question(primary, prompt(g.request, tags, spec, g.ids[j], kind, rule))


@dataclass(frozen=True)
class Step:
    follows: int | None
    result: Result
    pending: tuple


class Tutor:
    """The controller receives past returns, the public request and revealed results."""

    def __init__(self, model, method, tags, spec, *, recent=False, loose=False):
        self.model, self.method, self.tags, self.spec = model, method, tags, spec
        self.old = {}
        self.recent, self.loose = recent, loose

    def receive(self, block):
        if self.recent:
            self.old.clear()
        self.old.update((i + 1, y) for i, y in block.marks)

    def open(self, req):
        past = tuple((i, self.old[i]) for i in req.past if i in self.old)
        self.g = Graph(req, past)
        self.codes = self.model(req, past, self.loose).codes[self.method]
        self.state = Ledger()
        self.idx = 0

    def propose(self):
        j, src = self.codes[self.idx]
        for item in options(self.g, self.state, j):
            if item[0] == src:
                return question(self.g, self.tags, self.spec, j, *item)
        raise RuntimeError("Illegal action from policy")

    def observe(self, row):
        j, src = self.codes[self.idx]
        self.state = self.state.advance(
            j, src, row.mark, self.loose, row.move.kind == "compare"
        )
        remaining = self.g.n - (self.state.passed | self.state.failed).bit_count()
        self.idx += 1 + row.mark * ((1 << remaining) - 1)


def first_link(rows):
    if len(rows) > 1 and rows[1][1] == "compare":
        return rows[1]
    return next(
        (o for o in rows if o[0] == HISTORY), rows[1] if len(rows) > 1 else rows[0]
    )


class Filter(Tutor):
    """Post hoc control. Freeze the optimal FIFO priority and a fallback list.
    Link to the archive first, then the first justified curriculum rule.
    With filtering enabled put ungrounded items on the queue once.
    """

    def open(self, req):
        past = tuple((i, self.old[i]) for i in req.past if i in self.old)
        self.g = Graph(req, past)
        self.left = list(self.model(req, past).priority)
        self.queue = []
        self.state = Ledger()

    def propose(self):
        while True:
            first = bool(self.left)
            j = (self.left if first else self.queue).pop(0)
            available = list(options(self.g, self.state, j))
            if first and self.method == "filter" and len(available) == 1:
                self.queue.append(j)
                continue
            item = first_link(available)
            self.action = j, item[0]
            return question(self.g, self.tags, self.spec, j, *item)

    def observe(self, row):
        self.state = self.state.advance(
            *self.action, row.mark, compare=row.move.kind == "compare"
        )


def replay(episode, teacher, book, tags, spec, *, loose=False):
    req = episode.request
    if (
        set(dict(episode.old)) != set(req.past)
        or len(set(req.cases)) != len(req.cases)
        or set(req.past) & set(req.cases)
        or not set(episode.marks) <= {0, 1}
    ):
        raise ValueError("Invalid history or cases")
    for block in episode.history:
        teacher.receive(block)
    teacher.open(req)
    g = Graph(req, episode.old)
    truth = dict(zip(req.cases, episode.marks, strict=True))
    state = Ledger()
    log = []
    while truth:
        proposal = teacher.propose()
        case = proposal.move.case
        if case not in truth:
            raise ValueError("Repeated or unknown case")
        j = g.ids.index(case)
        choices = {
            question(g, tags, spec, j, *row): row[0] for row in options(g, state, j)
        }
        if proposal not in choices:
            raise ValueError("Unavailable teaching path")
        # Only the evaluator can inspect the selected answer, after commitment.
        y = truth.pop(case)
        code = spec["mapping"][req.module.course][tags[case - 1]["item"]]
        result = Result(
            proposal.move,
            y,
            "explain" if y else "repair",
            None if y else code,
            None if y else book.media[case - 1][TOPIC][0],
        )
        state = state.advance(
            j, choices[proposal], y, loose, proposal.move.kind == "compare"
        )
        log.append(
            Step(
                proposal.follows,
                result,
                tuple(i for k, i in enumerate(g.ids) if state.pending & (1 << k)),
            )
        )
        teacher.observe(result)
    return tuple(log)
