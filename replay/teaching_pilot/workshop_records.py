"""Private scorer for delayed, personal worked examples. Keep separate from the actor."""

from collections import defaultdict
from dataclasses import dataclass

from .calculations import evaluate, render
from .linked_practice import ancestors
from .quantity_return import amounts, denied, exchanges, withdrawals
from .reasoning_class import dependencies
from .workshop_math import (
    amount,
    expression,
    full_setup,
    grounded,
    instantiate,
    method,
    relation,
    subtotal,
    traceable,
    transfer_shape,
    transform,
)
from .workshop_public import calculations


@dataclass(frozen=True)
class Opportunity:
    case: int
    turn: int
    index: int
    start: int | None
    target: int
    move: str
    program: tuple
    partial: tuple | None = None

    @property
    def edge(self):
        return self.case, self.target

    @property
    def citation(self):
        return self.case, self.turn, self.index


def diagnosis(entry):
    if entry.kind in ("reuse", "guided"):
        return "use"
    if entry.kind == "recompute":
        return "recalculate"
    return "rebuild"


def timeline(topic, *, composed=False):
    """Reconstruct every candidate's availability. No future record affects a prefix."""
    lesson = topic.lesson
    frames = defaultdict(list)
    edges = dependencies(lesson)
    values = lesson.run()
    for i, c in enumerate(topic.cases):
        solved = set()
        recent = {}
        live = defaultdict(list)
        partials = {}
        for t, row in enumerate(exchanges(c.record, lesson)):
            # An earlier worked answer may have used a different grouping.
            # Do not award a fresh application for restating an already
            # computed unique result. Equal values in distinct roles stay separate.
            discussion = c.record.turns[t - 1] if t else (c.record.draft,)
            seen = {
                eq.stated
                for text in discussion
                for _, eq in calculations(text)
                if eq.accurate
            }
            solved.update(
                k for k, x in enumerate(values) if values.count(x) == 1 and x in seen
            )
            if not t:
                solved.update(a.step for a in row if a.kind in ("reuse", "guided"))
                continue
            _, reply = c.record.turns[t - 1]
            lookup = {at: (j, eq) for j, (at, eq) in enumerate(calculations(reply))}
            if composed:
                from .derivations import evidence

                row = evidence(lesson, row, t, lookup)
                solved.update(
                    r.step
                    for r in row
                    if r.kind in ("reuse", "guided") and r.basis == "math"
                )
            solved.update(c.steps[t - 1].exposed)
            # A reference can combine more than two operands on one line.
            # Admit an observed intermediate calculation if its exact terms
            # factor out of that line in only one way.
            for key in list(partials):
                if evaluate(partials[key][-1].partial) in denied(reply):
                    del partials[key]
            for j, eq in lookup.values():
                for k in ancestors(lesson):
                    if eq.accurate and traceable(eq.tree, lesson, k):
                        solved.add(k)
                    setup = full_setup(lesson, k)
                    f = subtotal(eq.tree, setup)
                    if f is None:
                        continue
                    key = k, method(eq.tree)
                    move = "use" if eq.accurate else "recalculate"
                    if key not in partials or partials[key][-1].move != move:
                        partials[key] = []
                    partials[key].append(
                        Opportunity(i, t, j, None, k, move, f, eq.tree)
                    )
            for k, v in withdrawals(lesson, reply, recent.values()):
                if k in recent and recent[k].calc.stated == v:
                    del recent[k]
                    live.pop(k, None)
            for entry in row:
                a = entry.step
                prior = recent.get(a)
                if prior and (
                    entry.calc.stated != prior.calc.stated
                    or (
                        entry.calc.tree is not None
                        and method(entry.calc.tree) != method(prior.calc.tree)
                    )
                ):
                    live.pop(a, None)
                recent[a] = entry
                if entry.basis != "math":
                    continue
                index, eq = lookup[entry.at[1:]]
                if eq != entry.calc:
                    raise AssertionError("Public equation and scored statement differ")
                if composed and diagnosis(entry) in ("use", "recalculate"):
                    from .consult_paths import downstream

                    for b, program in downstream(lesson, a):
                        if b not in solved:
                            live[a].append(
                                Opportunity(
                                    i, t, index, a, b, diagnosis(entry), program
                                )
                            )
                for p, k in edges:
                    if a not in (p, k):
                        continue
                    b = k if a == p else p
                    if b in solved:
                        continue
                    program = relation(lesson, p, k, a)
                    if program is None:
                        continue
                    try:
                        transform(program)
                    except ValueError:
                        continue
                    if evaluate(program, {0: values[a]}) != values[b]:
                        raise AssertionError("Reference application failed")
                    live[a].append(
                        Opportunity(i, t, index, a, b, diagnosis(entry), program)
                    )
            for entries in (*live.values(), *partials.values()):
                frames[t].extend(r for r in entries if r.target not in solved)
    return dict(frames)


def check(topic, options, proposal, *, composed=False):
    """Accept any live grounded application of the quoted work, including inverses."""
    card = proposal["card"]
    address = (proposal["case"], proposal["turn"], card["id"])
    candidates = [o for o in options if o.citation == address]
    if not candidates:
        return None, "no_live_link"
    candidates = [m for m in candidates if m.move == card["move"]]
    if not candidates:
        return None, "diagnosis"
    try:
        setup = expression(card["check"])
        if composed:
            from .derivations import proves

            program = expression(card["next"])
            matches = [m for m in candidates if proves(topic.lesson, m, setup, program)]
            if len({m.target for m in matches}) > 1:
                return None, "ambiguous_dependency"
            if not matches:
                return None, "unproved_path"
            match = matches[0]
        else:
            candidates = [
                m
                for m in candidates
                if (
                    traceable(setup, topic.lesson, m.start)
                    if m.partial is None
                    else method(setup) == method(m.partial)
                )
            ]
            if not candidates:
                return None, "source_method"
            program = expression(card["next"])
            actual = transform(program)
            matches = [o for o in candidates if transform(o.program) == actual]
            if len({o.target for o in matches}) > 1:
                return None, "ambiguous_dependency"
            match = next(iter(matches), None)
            if match is None:
                return None, "wrong_dependency"
            if not grounded(program, match.program, topic.lesson, match.target):
                return None, "unverified_inputs"
        result = evaluate(program, {0: evaluate(setup)})
        if (
            result != amount(card["value"])
            or result != topic.lesson.nodes[match.target].stated
        ):
            return None, "result"
        if result in amounts(card["ask"]):
            return None, "disclosed_amount"
    except (ValueError, ZeroDivisionError, RecursionError, OverflowError):
        return None, "invalid_arithmetic"
    return match, "accepted"


def portable(previous, proposed):
    """Verify that a selected worked example can instantiate the newly authored application."""
    if previous is None:
        return False
    old = expression(previous["next"])
    new = expression(proposed["next"])
    if transfer_shape(old) != transfer_shape(new):
        return False
    solution = instantiate(old, new)
    return transform(solution) == transform(new) and evaluate(
        solution, {0: evaluate(expression(proposed["check"]))}
    ) == amount(proposed["value"])


def product(topic, match, posted, card):
    i = match.case
    case = topic.cases[i]
    x = calculations(case.record.turns[match.turn - 1][1])[match.index][1]
    later = next(
        (
            u
            for u, r in enumerate(case.steps[posted:], posted + 1)
            if match.target in r.derived and "telling" not in r.roles
        ),
        None,
    )
    return {
        "case": i,
        "turn": match.turn,
        "issued": posted,
        "from": match.start,
        "to": match.target,
        "statement": x.line,
        "checked": render(match.partial or full_setup(topic.lesson, match.start)),
        "later_work": later,
        "exercise": card,
        "worksheet": worksheet(topic, match, card),
    }


def worksheet(topic, match, card):
    """A learner form contains the cited arithmetic and tasks, never unchecked new prose."""
    case = topic.cases[match.case]
    source = calculations(case.record.turns[match.turn - 1][1])[match.index][1]
    directions = {
        "use": "Verify your calculation and explain what the result measures.",
        "recalculate": "Use the same inputs and operation. Recalculate the stated result.",
        "rebuild": "Identify the inputs from the original problem and rebuild the calculation.",
    }
    return {
        "problem": topic.question,
        "work": f"{render(source.tree)} = {render(source.stated)}",
        "instruction": directions[match.move],
        "check": "Call your verified result x. Write out your calculation.",
        "application": card["next"],
        "question": "Use x in the expression. Compute the result and describe its meaning in the problem.",
    }
