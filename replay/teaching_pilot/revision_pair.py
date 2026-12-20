"""A teacher may use a single feedback turn to connect two pieces of actual work."""

from dataclasses import dataclass

from .calculations import canonical, render
from .linked_practice import Card


@dataclass(frozen=True)
class Pair:
    earlier: Card
    later: Card


def signature(e):
    return e.step, canonical(e.calc.tree), e.calc.stated


def relation(lesson, x, y):
    if x.step == y.step:
        if signature(x) == signature(y):
            return None
        if canonical(x.calc.tree) == canonical(y.calc.tree):
            return "calculation"
        return "method"
    if x.step in lesson.parents[y.step]:
        parent, child = x, y
    elif y.step in lesson.parents[x.step]:
        parent, child = y, x
    else:
        return None
    # A student may use the previous result or the corrected quantity independently.
    # A non-reference input must be supported by the corresponding actual attempt.
    for k, ref in child.carried:
        if k == parent.step and ref != parent.at:
            return None
    if parent.calc.stated != lesson.nodes[parent.step].stated:
        if child.kind == "carry" and any(k == parent.step for k, _ in child.carried):
            return "substitute"
        if child.carried:
            return "check_both"
        return "reconcile"
    return "connect"


def suggestions(lesson, work, t):
    for b in work.values():
        if b.at[0] != t:
            continue
        for a in work.values():
            if a.at >= b.at:
                continue
            kind = relation(lesson, a, b)
            if kind is None:
                continue
            yield a, b, kind


def comparison(kind, a, b, lesson):
    """Produce the prompt and the exact before/after trace used by the teacher."""
    prompts = {
        "check_both": "Check the intermediate value and the next calculation separately before combining them.",
        "substitute": "Keep the downstream method. Substitute the corrected intermediate result and recalculate.",
        "reconcile": "The input in the dependent calculation differs from the prerequisite result. Which value belongs there?",
        "connect": "Use the result of the prerequisite calculation in the dependent calculation. Explain which input it supplies.",
        "calculation": "The setup is unchanged. Recalculate and decide which result follows from it.",
        "method": "The setups differ. Explain which relationship is justified by the problem and solve it.",
    }
    return {
        "kind": kind,
        "question": prompts[kind],
        "work": tuple(f"{render(x.calc.tree)} = {x.calc.stated}" for x in (a, b)),
        "steps": (a.step, b.step),
        "direction": (
            "revision"
            if a.step == b.step
            else "forward"
            if a.step in lesson.parents[b.step]
            else "backward"
        ),
    }


def choose(lesson, work, t, already):
    options = []
    for x, y, kind in suggestions(lesson, work, t):
        if (signature(x), signature(y)) in already:
            continue
        # Correct a conflict before reinforcing a method. Break ties by
        # closeness to the final calculation and then latest relevant evidence.
        rank = (kind != "connect", lesson.final in (x.step, y.step), y.at, x.at)
        options.append((rank, x, y))
    if not options:
        return None
    _, a, b = max(options, key=lambda x: x[0])
    return Pair(Card.from_work(a), Card.from_work(b))
