"""A learner's part of a guided calculation, observed in a MathDial prefix."""

from dataclasses import dataclass
from fractions import Fraction

from .calculations import Slot, leaves, render, replace
from .derivations import evidence, proves_source, same
from .quantity_return import (
    Amount,
    Evidence,
    amounts,
    denied,
    named,
    question_step,
    read,
    withdrawals,
)
from .workshop_math import full_setup
from .workshop_public import calculations


def unfold(plan, target, keep=()):
    """A full derivation or an application with explicit learner inputs."""
    if target in keep:
        return Slot(target)
    table = {Slot(k): unfold(plan, k, keep) for k in plan.parents[target]}
    return replace(plan.nodes[target].tree, table)


def normalize_units(term):
    """For instance 3 feet per 1 yard and a factor of 3 express the same rate."""
    if not isinstance(term, tuple):
        return term
    op, a, b = term
    if op == "/" and b == 1:
        return normalize_units(a)
    return op, normalize_units(a), normalize_units(b)


def equivalent(a, b):
    return same(a, b) or same(normalize_units(a), normalize_units(b))


@dataclass(frozen=True)
class Submission:
    turn: int
    step: int
    value: Fraction
    line: str
    position: tuple
    basis: str
    outcome: str

    def export(self):
        return {
            "turn": self.turn,
            "step": self.step,
            "value": str(self.value),
            "line": self.line,
            "position": list(self.position),
            "basis": self.basis,
            "outcome": self.outcome,
        }


def used_inputs(plan, k, eq, problem, prompt):
    """Identify a submitted operand by its role in a complete downstream equation.

    Never attribute a numeric mention on its own. Exclude givens, disclosures and
    repeated literal roles. This is evidence of use, not a derivation of the input.
    """
    setup = full_setup(plan, k)
    if not eq.accurate or not equivalent(eq.tree, setup):
        return
    operands = list(leaves(setup))
    for j in plan.parents[k]:
        v = plan.nodes[j].stated
        if operands.count(v) != 1 or plan.run().count(v) != 1:
            continue
        if v in amounts(problem) or v in amounts(prompt) or v not in leaves(eq.tree):
            continue
        yield j, v


def submissions(plan, problem, turns):
    """Use a name, a question about a specific quantity, or an actual calculation.

    Neither the requested blank nor an answer lookup by value participates in
    attribution. Some verbal claims and alternative methods remain unattributed.
    """
    history = {}
    current = {}
    for n, (q, a) in enumerate(turns, 1):
        removed = {k for k, _ in withdrawals(plan, a, current.values())}
        for k in removed:
            current.pop(k, None)
        raw = tuple(read(plan, problem, n, q, a, history))
        lookup = {at: (j, eq) for j, (at, eq) in enumerate(calculations(a))}
        row = evidence(plan, raw, n, lookup)
        new = {}
        embedded = {}
        for e in row:
            if e.basis not in ("math", "name", "question") or e.calc.stated in denied(
                e.calc.line
            ):
                continue
            k = e.step
            wrong_setup = e.basis == "math" and e.kind in ("rebuild", "carry")
            if wrong_setup and k not in (
                question_step(plan, q, history),
                named(plan, e.calc.line),
            ):
                continue
            expected = plan.nodes[k].stated
            if e.basis == "math" and not wrong_setup:
                if not proves_source(plan, k, e.calc.tree):
                    continue
                for j, v in used_inputs(plan, k, e.calc, problem, q):
                    embedded[j] = Submission(
                        n, j, v, e.calc.line, e.at, "operand", "returned"
                    )
            if wrong_setup or e.calc.stated != expected:
                status = "revise"
            elif e.mentioned or expected in amounts(q):
                status = "shown"
            else:
                status = "returned"
            s = Submission(n, k, e.calc.stated, e.calc.line, e.at, e.basis, status)
            if (
                k in new
                and new[k].basis == "math"
                and s.basis != "math"
                and new[k].value == s.value
            ):
                continue
            new[k] = s
            current[k] = e
        for j, entry in embedded.items():
            if j not in current and j not in removed and entry.value not in denied(a):
                new.setdefault(j, entry)
                current[j] = Evidence(
                    j,
                    entry.position,
                    Amount(entry.value, entry.line),
                    "justify",
                    (),
                    "operand",
                    False,
                )
        yield removed, new


@dataclass(frozen=True)
class Page:
    """Teacher supplies a calculation and leaves the requested result blank."""

    target: int
    formula: tuple
    inputs: tuple
    correction: Submission | None = None
    revises: int | None = None

    def prompt(self, plan):
        lines = []
        if self.revises:
            lines.append(
                f"Return to the question from visit {self.revises}. Keep what you have already established."
            )
        if self.correction:
            lines.append(
                f'Revisit your earlier statement "{self.correction.line}" and explain which step to change.'
            )
        for s in self.inputs:
            lines.append(
                f"Use [{s.step + 1}] for {plan.nodes[s.step].line} from your work on visit {s.turn}."
            )
        lines.append(
            f"Find {plan.nodes[self.target].line}. Show how you get the result and explain the units."
        )
        lines.append(render(self.formula) + " = ____")
        return " ".join(lines)

    def export(self, plan):
        return {
            "target": self.target,
            "quantity": plan.nodes[self.target].line,
            "calculate": render(self.formula),
            "revises": self.revises,
            "prompt": self.prompt(plan),
            "inputs": [s.export() for s in self.inputs],
            "repair": self.correction.export() if self.correction else None,
        }


def sources(plan, k, available):
    """Stop at each nearest documented quantity, preserving parallel branches."""
    if k in available:
        return {k}
    return {j for a in plan.parents[k] for j in sources(plan, a, available)}


class Notebook:
    """Public and private notebooks use distinct graphs and evidence streams."""

    def __init__(self, plan):
        self.plan = plan
        self.active = {}
        self.pending = {}
        self.answers = {}
        self.failures = {}
        self.retracted = []
        self.turn = 0

    def available(self, *, handoff=True, recent=False):
        result = {}
        for k, s in self.active.items():
            if recent and s.turn != self.turn:
                continue
            if s.outcome != "returned":
                continue
            if s.basis == "math" or (
                handoff and self.answers.get(k, (None, None))[1] == s
            ):
                result[k] = s
        return result

    def menu(self, *, handoff=True, recent=False, revise=True):
        """Direct paths remain available. A verified earlier response can fill an input."""
        active = self.available(handoff=handoff, recent=recent)
        result = []
        for k in range(len(self.plan.nodes)):
            if k in self.answers or k in self.pending:
                continue
            old = self.active.get(k)
            if old and old.outcome != "revise":
                continue
            if old and recent and old.turn != self.turn:
                old = None
            related = {
                i for p in self.plan.parents[k] for i in sources(self.plan, p, active)
            }
            if related:
                tree = unfold(self.plan, k, related)
                result.append(
                    Page(k, tree, tuple(active[i] for i in sorted(related)), old)
                )
            result.append(Page(k, unfold(self.plan, k), (), old))
        if revise:
            for k, (asked, prior) in self.pending.items():
                # A student can complete a proper subproblem after a longer
                # question was posted. Only offer genuinely shorter rework.
                old = {s.step for s in prior.inputs}
                candidates = {
                    i: s for i, s in active.items() if i in old or s.turn >= asked
                }
                if not old.issubset(candidates):
                    continue
                cut = {
                    i
                    for p in self.plan.parents[k]
                    for i in sources(self.plan, p, candidates)
                }
                if not cut - old:
                    continue
                formula = unfold(self.plan, k, cut)
                if len(list(leaves(formula))) >= len(list(leaves(prior.formula))):
                    continue
                result.append(
                    Page(
                        k,
                        formula,
                        tuple(candidates[i] for i in sorted(cut)),
                        revises=asked,
                    )
                )
        return result

    def post(self, page):
        current = self.pending.get(page.target)
        if page.revises is not None:
            if not current or page.revises != current[0] or page.revises > self.turn:
                raise ValueError("No such pending worksheet")
            if len(list(leaves(page.formula))) >= len(list(leaves(current[1].formula))):
                raise ValueError("No new work to incorporate")
        elif current or page.target in self.answers:
            raise ValueError("This question is already open or answered")
        if any(s.turn > self.turn or self.active.get(s.step) != s for s in page.inputs):
            raise ValueError("Invalid student source")
        self.pending[page.target] = (page.revises or self.turn + 1, page)

    def release(self, changes):
        """A contribution must be made during or after the visit that posed the question."""
        self.turn += 1
        removed, new = changes
        for k in removed:
            self.active.pop(k, None)
        replaced = {
            k
            for k, s in new.items()
            if k in self.active
            and (s.value != self.active[k].value or s.outcome == "revise")
        }
        invalid = set(removed) | replaced
        for k in invalid:
            if k in self.answers:
                self.retracted.append(self.answers[k][0])
                self.answers.pop(k)
        # A withdrawn premise also reopens any outstanding follow-up using it.
        for k, (asked, page) in list(self.pending.items()):
            if any(s.step in invalid for s in page.inputs):
                self.retracted.append(asked)
                self.pending.pop(k)
        for k, s in new.items():
            if s.turn != self.turn:
                raise ValueError("Unopened reply")
            previous = self.active.get(k)
            if (
                previous
                and previous.outcome == "returned"
                and s.value == previous.value
                and s.outcome != "revise"
                and (
                    s.outcome == "shown"
                    or (
                        s.basis != "math"
                        and (previous.basis == "math" or k in self.answers)
                    )
                )
            ):
                continue
            self.active[k] = s
            if k not in self.pending:
                continue
            asked, _ = self.pending.pop(k)
            if s.outcome == "returned":
                self.answers[k] = (asked, s)
            else:
                self.failures[asked] = s
        return new


def match_role(own, k, reference):
    """Match a teacher quantity by its derivation, never its numerical value alone."""
    tree = unfold(own, k)
    matches = [
        j
        for j in range(len(reference.nodes))
        if equivalent(tree, unfold(reference, j)) or proves_source(reference, j, tree)
    ]
    if len(matches) == 1:
        return matches[0]
