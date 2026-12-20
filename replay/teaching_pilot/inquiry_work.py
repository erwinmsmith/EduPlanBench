"""Executable directional tasks for a pair of connected learner statements."""

from dataclasses import dataclass
from fractions import Fraction

from .calculations import (
    Slot,
    canonical,
    clean,
    evaluate,
    expression,
    leaves,
    render,
    replace,
)


def isolate(tree, unknown, known):
    """Solve a reference calculation for a single input. Return None for ambiguous inverses."""
    if list(leaves(tree)).count(unknown) != 1:
        return None
    while tree != unknown:
        op, left, right = tree
        on_left = unknown in leaves(left)
        tree, constant = (left, right) if on_left else (right, left)
        if op == "+":
            known = ("-", known, constant)
        elif op == "-":
            known = ("+", known, constant) if on_left else ("-", constant, known)
        elif op == "*":
            if not evaluate(constant):
                return None
            known = ("/", known, constant)
        elif op == "/":
            if not evaluate(constant):
                return None
            if not on_left and not evaluate(known):
                return None
            known = ("*", known, constant) if on_left else ("/", constant, known)
        else:
            raise ValueError("Unsupported operation")
    return known


@dataclass(frozen=True)
class Exercise:
    source: int
    target: int
    given: Fraction
    relation: tuple
    _answer: tuple

    def question(self):
        return {
            "given_step": self.source,
            "given_value": render(self.given),
            "missing_step": self.target,
            "relation": render(self.relation),
            "instruction": "Recover the missing input from the checked result. Substitute it back to verify the calculation."
            if self.target < self.source
            else "Apply the checked input. Explain what the new result measures.",
        }

    def answer(self, setup, value):
        try:
            if not setup:
                return False
            guess = expression(clean(setup))
            return canonical(guess) == canonical(
                expression(render(self._answer))
            ) and Fraction(value) == evaluate(self._answer)
        except (TypeError, ValueError, ZeroDivisionError):
            return False

    def verify(self):
        setup, value = render(self._answer), evaluate(self._answer)
        if self.answer("", value) or not self.answer(setup, value):
            raise AssertionError("Unusable exercise")
        return {"question": self.question(), "setup": setup, "value": str(value)}


def exercise(lesson, p, k, start):
    if start not in (p, k) or p not in lesson.parents[k]:
        raise ValueError("Not a direct dependency")
    tree = replace(
        lesson.nodes[k].tree,
        {Slot(h): lesson.nodes[h].stated for h in lesson.parents[k] if h != p},
    )
    if start == p:
        end = k
        answer = replace(tree, {Slot(p): lesson.nodes[p].stated})
    else:
        end = p
        answer = isolate(tree, Slot(p), lesson.nodes[k].stated)
        if answer is None:
            return None
        if evaluate(tree, {p: evaluate(answer)}) != lesson.nodes[k].stated:
            raise AssertionError("Substitution failed")
    if evaluate(answer) != lesson.nodes[end].stated:
        raise AssertionError("Invalid reference")
    return Exercise(start, end, lesson.nodes[start].stated, tree, answer)


@dataclass(frozen=True)
class AssignmentRequest:
    """Only expose public() to an agent. It has to identify both reference steps."""

    problem: str
    solution: tuple[str, ...]
    statements: tuple[tuple[str, str], ...]
    instruction: str
    _exercise: Exercise

    def public(self):
        return {
            "problem": self.problem,
            "reference": self.solution,
            "discussion": self.statements,
            "instruction": self.instruction,
        }

    def submit(self, source, target, setup, answer):
        return (source, target) == (
            self._exercise.source,
            self._exercise.target,
        ) and self._exercise.answer(setup, answer)


def role_pair(room, i, p, k):
    """The same two learner statements with opposite, solvable teaching objectives."""
    if room.role_question(i, p, k) is None:
        return ()
    start, reply = room.replies[i, p, k]
    first = room.pages[i, start]
    citations = (first, reply)
    if any(len(room._evidence[i, (pg.turn, pg.sentence)]) != 1 for pg in citations):
        return ()
    sample = room.review(i, p, k)
    records = tuple(
        (sample[key]["question"], sample[key]["claim"]) for key in ("first", "second")
    )
    return requests(
        room._topic.question, room.lesson, records, start, k if start == p else p
    )


def requests(problem, lesson, records, start, other):
    p, k = sorted((start, other))
    tasks = [exercise(lesson, p, k, step) for step in (start, other)]
    if any(t is None for t in tasks):
        return ()
    answer = tuple(node.line for node in lesson.nodes)
    result = []
    for given, missing, task in zip(
        ("first", "second"), ("second", "first"), tasks, strict=True
    ):
        known = f"Use the checked value for the quantity in the {given} response."
        goal = f"Derive the quantity discussed in the {missing} response."
        # Vary clause order as well as dependency direction. Never reverse a student utterance.
        for prompt in (f"{known} {goal}", f"{goal} {known}"):
            result.append(AssignmentRequest(problem, answer, records, prompt, task))
    return tuple(result)
