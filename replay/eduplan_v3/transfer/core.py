"""An irreversible lesson, followed by a time-ordered, independent evidence request."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from ..curriculum.core import Graph


@dataclass(frozen=True, order=True)
class Route:
    chapter: int
    topic: str
    skill: str


@dataclass(frozen=True, order=True)
class Action:
    route: Route
    # -1 denotes a direct explanation using only the current case and lecture.
    example: int = -1
    # After an observed success, this case can now anchor a return to an earlier error.
    revisit: int = -1

    def source(self, ctx):
        return self.revisit if self.revisit != -1 else ctx.current


@dataclass(frozen=True)
class Context:
    """Only disclosed attempts and material already demonstrated. No row or future clock."""

    history: tuple[tuple[int, int], ...]
    demonstrated: frozenset[int] = frozenset()

    @property
    def current(self):
        return self.history[-1][0]

    @property
    def mode(self):
        return "apply" if self.history[-1][1] else "repair"


@dataclass(frozen=True)
class Lesson:
    decision: Action
    current: int
    mode: str
    video: str
    example_role: str


@dataclass(frozen=True)
class Record:
    case: int
    grade: int
    tick: float
    day: int
    direct_id: bool


@dataclass(frozen=True)
class State:
    context: Context
    tick: float
    day: int


@dataclass(frozen=True)
class Transition:
    lesson: Lesson
    response: Record | None
    following: State | None
    status: str
    withheld: int
    cue_seen: bool


class Syllabus:
    """Course-local handles replace all private item keys. No submissions in this object."""

    def __init__(self, spec, materials, stems, stem_keys):
        graph = Graph(spec, materials)
        if graph.skills is None:
            raise ValueError("Operation annotations required")
        keys = graph.order
        index = {k: i for i, k in enumerate(keys)}
        self.goal = spec.get("goal")
        self.end = spec["end"]
        self.focus = frozenset(index[h] for h in graph.focus)
        self.rank = tuple(graph.nodes[h][0] for h in keys)
        self.text = tuple(stems.get(h, "") for h in keys)
        self.labels = {
            int(i): materials[k]["chapter"] for i, k in spec["materials"].items()
        }
        self.name = materials[spec["materials"][str(self.end)]]["course"]
        identifiers = {}
        self.family = tuple(
            identifiers.setdefault(stem_keys[h], i) for i, h in enumerate(keys)
        )
        self.media = tuple(
            {x: tuple(sorted(vs)) for x, vs in graph.cues[h].items()} for h in keys
        )
        self.skills = tuple(tuple(graph.skills[h]) for h in keys)
        tests = [defaultdict(set) for h in keys]
        examples = [defaultdict(set) for h in keys]
        for h, links in graph.links.items():
            j = index[h]
            for p, xs in links.items():
                i = index[p]
                if self.family[i] == self.family[j]:
                    continue
                for x in xs:
                    for op in graph.operations[h][p]:
                        tests[i][Route(self.rank[j], x, op)].add(j)
                        examples[j][x, op].add(i)
        self.tests = tuple(
            {key: tuple(sorted(v)) for key, v in group.items()} for group in tests
        )
        self.examples = tuple(
            {key: tuple(sorted(v)) for key, v in group.items()} for group in examples
        )

    def used(self, ctx):
        return {self.family[i] for i, y in ctx.history} | {
            self.family[i] for i in ctx.demonstrated
        }

    def menu(self, ctx):
        """Offer only routes with at least one still independent catalog case.
        Whether that case was ever submitted is unknown to the controller.
        """
        retired = self.used(ctx)
        i = ctx.current
        choices = []
        prior = dict(ctx.history)
        previous = {self.family[j]: y for j, y in ctx.history}
        for route, tests in sorted(self.tests[i].items()):
            available = {self.family[j] for j in tests} - retired
            if not available:
                continue
            choices.append(Action(route))
            for j in self.examples[i].get((route.topic, route.skill), ()):
                # A past error is not a successful model answer. Direct repair remains legal.
                if previous.get(self.family[j]) == 0:
                    continue
                if available - {self.family[j]}:
                    choices.append(Action(route, j))
        if ctx.mode == "apply":
            for old, y in sorted(prior.items()):
                if y or self.family[old] == self.family[i]:
                    continue
                for route, tests in sorted(self.tests[old].items()):
                    if old not in self.examples[i].get((route.topic, route.skill), ()):
                        continue
                    if {self.family[j] for j in tests} - retired:
                        choices.append(Action(route, i, old))
        return tuple(choices)

    def role(self, ctx, action):
        j = action.example
        if j == -1:
            return "direct"
        prior = dict(ctx.history)
        if self.family[j] in {self.family[k] for k in prior}:
            return "successful"
        if self.family[j] in {self.family[k] for k in ctx.demonstrated}:
            return "demonstrated"
        return "new_solution"

    def lesson(self, ctx, action):
        if action not in self.menu(ctx):
            raise ValueError("Unlinked example or no independent assessment left")
        source = action.source(ctx)
        return Lesson(
            action,
            source,
            "revisit" if action.revisit != -1 else ctx.mode,
            self.media[source][action.route.topic][0],
            self.role(ctx, action),
        )

    def remaining(self, ctx, action):
        retired = self.used(ctx)
        if action.example != -1:
            retired.add(self.family[action.example])
        return tuple(
            j
            for j in self.tests[action.source(ctx)][action.route]
            if self.family[j] not in retired
        )


class Replay:
    """Private evaluator. A policy gets the Syllabus, Context and legal actions only."""

    def __init__(self, book, events, plays=None):
        self.book = book
        self.events = tuple(events)
        if any(
            e.grade not in (0, 1) or not 0 <= e.case < len(book.rank)
            for e in self.events
        ):
            raise ValueError("Invalid recorded outcome")
        if any(a.tick > b.tick for a, b in zip(self.events, self.events[1:])):
            raise ValueError("Unordered submission stream")
        self.plays = plays or {}

    def roots(self):
        for e in self.events:
            if not e.grade:
                # At a tied timestamp all grades in the batch are already visible.
                history = tuple(
                    (p.case, p.grade)
                    for p in self.events
                    if p.tick <= e.tick and p is not e
                )
                yield e, State(Context((*history, (e.case, e.grade))), e.tick, e.day)

    def advance(self, state, action):
        ctx = state.context
        lesson = self.book.lesson(ctx, action)
        remaining = self.book.remaining(ctx, action)
        pool = self.book.tests[lesson.current][action.route]
        missed = set()
        found = []
        # Even an off-route attempt absent from the teacher's view spoils a
        # subsequent copy. Equal timestamps never supply an invented order.
        first = {}
        for e in self.events:
            if found and e.tick > found[0].tick:
                break
            initial = first.setdefault(self.book.family[e.case], e.tick)
            if e.tick <= state.tick or e.case not in pool:
                continue
            if e.case not in remaining or initial != e.tick:
                missed.add(self.book.family[e.case])
            else:
                found.append(e)
        if len(found) != 1:
            status = "simultaneous" if found else "unobserved"
            return Transition(lesson, None, None, status, len(missed), False)
        check = found[0]
        seen = any(
            x == action.route.topic
            and v == lesson.video
            and state.tick < start <= end < check.tick
            for x, v, start, end in self.plays.get(
                str(self.book.rank[lesson.current]), ()
            )
        )
        disclosed = ctx.demonstrated
        if action.example != -1:
            disclosed = disclosed | {action.example}
        next_ctx = Context((*ctx.history, (check.case, check.grade)), disclosed)
        future = State(next_ctx, check.tick, check.day)
        if check.case in self.book.focus and check.grade:
            status = "target_correct"
            future = None
        elif not self.book.menu(next_ctx):
            status = "no_independent_case"
            future = None
        else:
            status = "continue"
        return Transition(lesson, check, future, status, len(missed), seen)

    def play(self, state, policy):
        steps = []
        while state is not None and (menu := self.book.menu(state.context)):
            act = policy(self.book, state.context, menu)
            step = self.advance(state, act)
            steps.append(step)
            state = step.following
        return steps


@dataclass(frozen=True)
class Reach:
    check: bool
    target: bool
    success: bool
    all_paired_target: bool


def search(env):
    """Exact availability, not a deployable teacher. Independent existential queries."""

    @lru_cache(None)
    def branch(state, action):
        step = env.advance(state, action)
        direct = step.response is not None and step.response.case in env.book.focus
        more = (
            possible(step.following)
            if step.following
            else Reach(False, False, False, False)
        )
        return Reach(
            step.response is not None,
            direct or more.target,
            (direct and bool(step.response.grade)) or more.success,
            action.example != -1 and (direct or more.all_paired_target),
        )

    @lru_cache(None)
    def possible(state):
        options = [branch(state, a) for a in env.book.menu(state.context)]
        return Reach(
            *(any(getattr(o, k) for o in options) for k in Reach.__annotations__)
        )

    return possible, branch
