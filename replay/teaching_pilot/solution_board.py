"""A class builds one worked correction out of distinct MathDial submissions."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from .calculations import Slot, leaves, render, replace
from .linked_practice import ancestors
from .quantity_return import denied
from .response_sheet import equivalent, submissions, unfold
from .workshop_public import calculations


@dataclass(frozen=True)
class Line:
    pupil: int
    visit: int
    position: tuple
    step: int
    needs: tuple
    basis: str
    line: str
    period: int

    @property
    def address(self):
        return self.pupil, self.position, self.step


@dataclass(frozen=True)
class Move:
    method: str
    pupil: int
    target: int | None = None
    examples: tuple = ()
    repair: tuple | None = None
    opening: int | None = None


@lru_cache
def paths(plan, k):
    """All ways to stop expanding at an actual intermediate or continue through it."""
    parents = plan.parents[k]
    for_child = [[(Slot(p), frozenset({p})), *paths(plan, p)] for p in parents]
    return tuple(
        dict.fromkeys(
            (
                replace(
                    plan.nodes[k].tree,
                    {Slot(p): v[0] for p, v in zip(parents, comb, strict=True)},
                ),
                frozenset().union(*(v[1] for v in comb)),
            )
            for comb in product(*for_child)
        )
    )


@lru_cache
def requires(plan, k, tree):
    """Determine which subtotals the student actually used, including shortcuts."""
    values = {Slot(i): n.stated for i, n in enumerate(plan.nodes)}
    possible = {
        deps
        for formula, deps in paths(plan, k)
        if equivalent(replace(formula, values), tree)
    }
    if len(possible) == 1:
        return tuple(sorted(possible.pop()))
    # A fully explicit derivation is sufficient even if an intermediate coincides
    # numerically with another quantity.
    if frozenset() in possible:
        return ()
    return None


def inputs(plan, k, examples):
    keys = {x.step for x in examples}
    return unfold(plan, k, keys)


def worksheet(plan, move):
    if move.method == "wait":
        return "Wait for outstanding work."
    if move.method == "listen":
        return "Listen to the next exchange."
    if move.method == "explain":
        x = move.examples[0]
        node = plan.nodes[move.target]
        rel = replace(
            node.tree,
            {Slot(i): plan.nodes[i].stated for i in plan.parents[move.target]},
        )
        meaning = "Correct the claim" if x.basis == "error" else "Justify the quantity"
        return (
            f"{meaning} in learner {x.pupil + 1}’s work on visit {x.visit}, “{x.line}”. "
            f"For {node.line}, use {render(rel)} = {render(node.stated)}. Show where each input came from."
        )
    if move.method == "present":
        return "Discuss the submitted work for " + plan.nodes[move.target].line + "."
    parts = []
    if move.opening is not None:
        parts.append(f"Revisit the question from period {move.opening}.")
    if move.repair is not None:
        parts.append(
            f"Check the claim from visit {move.repair[0]} and correct the reasoning."
        )
    for line in move.examples:
        parts.append(
            f"Use [{line.step + 1}] for {plan.nodes[line.step].line} from learner {line.pupil + 1}, visit {line.visit}."
        )
    parts.append("Find " + plan.nodes[move.target].line + " and show the calculation.")
    parts.append(render(inputs(plan, move.target, move.examples)) + " = ____")
    return " ".join(parts)


def closure(lines):
    """A solution is complete only when all its operand dependencies close."""
    reached = {}
    while True:
        before = len(reached)
        for line in lines:
            if line.step not in reached and all(p in reached for p in line.needs):
                reached[line.step] = line
        if len(reached) == before:
            return reached


def dependencies(plan, goal, complete, lines):
    """Find the still missing work behind a posted calculation."""
    if goal in complete or goal is None or goal < 0:
        return set()
    posted = [x for x in lines if x.step == goal]
    if not posted:
        return {goal}
    return set().union(
        *(dependencies(plan, p, complete, lines) for x in posted for p in x.needs)
    )


def chain(plan, k, by_step):
    support = {}

    def visit(p):
        if p in by_step:
            card = by_step[p]
            for d in card.needs:
                visit(d)
            support[p] = card
        else:
            for d in plan.parents[p]:
                visit(d)

    for parent in plan.parents[k]:
        visit(parent)
    return tuple(support.values())


class Board:
    """A private notebook per participant and a shared, cited solution."""

    reader = staticmethod(submissions)
    prerequisites = staticmethod(requires)

    def __init__(self, plan, problem, records):
        self.plan = plan
        self.problem = problem
        self.records = records
        self.readers = [self.reader(plan, problem, t) for t in records]
        self.visits = [0] * len(records)
        self.working = set()
        self.pending = {}
        self.errors = {}
        self.notes = {}
        self.posted = {}
        self.history = [[] for _ in records]
        self.events = []
        self.prompts = {}
        self.period = 0
        self.goals = ancestors(plan)
        for j, seq in enumerate(records):
            if seq:
                self.read(j)

    def cue(self, j):
        n = self.visits[j]
        return self.records[j][n][0] if n < len(self.records[j]) else None

    def erase(self, j, k):
        for address, line in list(self.notes.items()):
            if line.pupil == j and line.step == k:
                self.notes.pop(address)
                self.posted.pop(address, None)
        for address, line in list(self.prompts.items()):
            if line.pupil == j and line.step == k and line.basis != "bridge":
                self.prompts.pop(address)
                self.posted.pop(address, None)
        self.errors.pop((j, k), None)

    def read(self, j):
        n = self.visits[j]
        prompt, reply = self.records[j][n]
        self.visits[j] += 1
        self.history[j].append((prompt, reply))
        removed, new = next(self.readers[j])
        eqs = {at: eq for at, eq in calculations(reply)}
        for k in removed:
            self.erase(j, k)
        added = []
        for k, s in new.items():
            if k not in self.goals:
                continue
            key = j, k
            if s.outcome == "revise":
                self.erase(j, k)
                self.errors[key] = s.position
                example = Line(
                    j,
                    n + 1,
                    s.position,
                    k,
                    self.plan.parents[k],
                    "error",
                    s.line,
                    self.period,
                )
                self.prompts[example.address] = example
                self.pending.pop(key, None)
                continue
            if s.outcome != "returned":
                self.pending.pop(key, None)
                continue
            if s.basis in ("operand", "demonstrated"):
                example = Line(
                    j,
                    n + 1,
                    s.position,
                    k,
                    self.plan.parents[k],
                    "implicit" if s.basis == "operand" else "guided",
                    s.line,
                    self.period,
                )
                self.prompts[example.address] = example
                continue
            self.errors.pop(key, None)
            for address, old in list(self.prompts.items()):
                if (
                    old.step == k
                    and old.pupil == j
                    and old.basis == "error"
                    and address not in self.posted
                ):
                    self.prompts.pop(address)
            active = self.pending.pop(key, None)
            if s.basis == "math":
                eq = eqs.get(s.position[1:])
                if eq is None or not eq.accurate:
                    continue
                deps = self.prerequisites(self.plan, k, eq.tree)
            elif active is not None:
                # A correct verbal answer to a guided question fills its blank.
                # It cannot certify any of the intermediate subtotals by itself.
                deps = tuple(self.plan.parents[k])
            else:
                example = Line(
                    j,
                    n + 1,
                    s.position,
                    k,
                    self.plan.parents[k],
                    "claim",
                    s.line,
                    self.period,
                )
                self.prompts[example.address] = example
                continue
            if deps is None:
                continue
            line = Line(j, n + 1, s.position, k, deps, s.basis, s.line, self.period)
            self.notes[line.address] = line
            added.append(line)
            if active is not None:
                self.post(line, "answer")
        # Students keep working independently until a request for help,
        # an error, or a retraction calls for teacher attention.
        self.working.discard(j)
        if self.cue(j) is not None and not (
            removed
            or any(x.outcome == "revise" for x in new.values())
            or denied(reply)
            or "?" in reply
        ):
            self.working.add(j)
        self.events.append((self.period, j, n + 1, tuple(added)))

    def post(self, line, how):
        if line.address in self.posted and self.posted[line.address][0] == line:
            return
        if (self.prompts if how == "explain" else self.notes).get(line.address) != line:
            raise ValueError("The cited work is not live")
        self.posted.setdefault(line.address, (line, how, self.period))

    @property
    def public(self):
        return tuple(x[0] for x in self.posted.values())

    def advance(self, move, called=None):
        self.period += 1
        active = set(self.working) if called is None else set(called)
        if move is not None:
            for line in move.examples:
                self.post(
                    line,
                    {"present": "discussion", "explain": "explain"}.get(
                        move.method, "example"
                    ),
                )
            j = move.pupil
            if move.method in ("ask", "listen"):
                active.add(j)
            if (
                called is None
                and move.method in ("present", "explain")
                and self.cue(j) is not None
            ):
                active.add(j)
            if move.method == "ask":
                self.pending[j, move.target] = (
                    move.opening or self.period,
                    move.examples,
                )
        for j in sorted(active):
            self.read(j)
        return tuple(sorted(active))

    def personal(self, j):
        """A peer can illustrate a subtotal but cannot supply this learner's endpoint."""
        return tuple(
            x for x in self.public if x.step != self.plan.final or x.pupil == j
        )

    def retained(self, x, recent):
        if x.address in self.posted or not recent:
            return True
        if recent == "personal":
            return x.visit == self.visits[x.pupil]
        return x.period == self.period

    def menu(self, *, recent=False, share=True, revisit=True, explain=True):
        current = [x for x in self.notes.values() if self.retained(x, recent)]
        result = []

        def addressed(x):
            current = self.personal(x.pupil)
            if x.address in self.posted or x.step in closure(current):
                return True
            return any(
                set(y.needs) <= set(x.needs) for y in current if y.step == x.step
            )

        for x in current:
            if addressed(x):
                continue
            result.append(Move("present", x.pupil, x.step, (x,)))
        if explain:
            for x in self.prompts.values():
                if addressed(x) or not self.retained(x, recent):
                    continue
                result.append(Move("explain", x.pupil, x.step, (x,)))
        for j in range(len(self.records)):
            if self.cue(j) is None:
                continue
            usable = [
                x for x in current if share or x.pupil == j or x.address in self.posted
            ]
            by_step = closure(self.public + tuple(usable))
            reached = closure(self.personal(j))
            for k in self.goals:
                if k in reached:
                    continue
                opening, prior = self.pending.get((j, k), (None, ()))
                problem = self.errors.get((j, k))
                if recent == "personal" and problem:
                    if problem[0] != self.visits[j]:
                        problem = None
                elif (
                    recent
                    and problem
                    and self.history[j]
                    and not any(
                        p == self.period and a == j and n == problem[0]
                        for p, a, n, _ in self.events
                    )
                ):
                    problem = None
                if opening is None:
                    result.append(Move("ask", j, k, (), problem))
                elif not revisit:
                    continue
                # Display a connected set of worked examples, including any
                # evidence required to justify a classmate's shorthand.
                linked = chain(self.plan, k, by_step)
                if not linked:
                    continue
                if opening and len(list(leaves(inputs(self.plan, k, linked)))) >= len(
                    list(leaves(inputs(self.plan, k, prior)))
                ):
                    continue
                result.append(Move("ask", j, k, linked, problem, opening))
            if j not in self.working:
                result.append(Move("listen", j))
        if self.working:
            result.append(Move("wait", -1))
        return result
