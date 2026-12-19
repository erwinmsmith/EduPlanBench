"""Build the same content graph for every learner with a given submission roster."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from ..derivation.core import Module, Rule, modules, task
from ..derivation.linked import joined


@dataclass(frozen=True)
class Lesson(Module):
    contrasts: tuple = ()


@dataclass(frozen=True)
class Agenda:
    lesson: Lesson
    left: frozenset
    right: frozenset


def agendas(lib, labels):
    base = list(modules(lib, labels))
    prior = list(joined(base))
    courses = {lib[g].name: g for g in labels}
    path = Path(__file__).parent
    repairs = json.loads((path / "repairs.json").read_text())
    for n, s in enumerate(json.loads((path / "seminars.json").read_text())):
        c = s["course"]
        g = courses[c]
        a, b = frozenset(s["left"]), frozenset(s["right"])
        ids = a | b
        past = tuple(s["past"])
        if not (a - b and b - a and a & b) or ids.intersection(past):
            raise ValueError("Need shared and distinct cases")
        if n < len(prior):
            original = prior[n]
            if (
                original.course != g
                or set(original.cases) != ids
                or original.past != past
            ):
                raise ValueError("Changed original seminar")
            rules = list(original.rules)
        else:
            rules = [
                r
                for m in base
                if m.course == g
                for r in m.rules
                if r.child in ids and set(r.parents) <= ids.union(past)
            ]
        rules.extend(Rule(tuple(x), i, q) for x, i, q in s["rules"])
        rules = tuple(dict.fromkeys(rules))
        other = []
        for i, j, prompt in repairs[c]:
            if (
                i in ids
                and j in ids
                and not any(r.child == i and j in r.parents for r in rules)
            ):
                other.append(Rule((j,), i, prompt))
        m = Lesson(s["name"], g, past, rules, tuple(other))
        if set(m.cases) != ids or any(i - 1 not in labels[g] for i in ids.union(past)):
            raise ValueError("Missing course question")
        known = set(past)
        for _ in ids:
            known.update(r.child for r in rules if set(r.parents) <= known)
        if not ids <= known:
            raise ValueError("Unreachable topic")
        yield Agenda(m, a, b)


def project(r, agenda):
    """Use intact rules only. Missing premises do not turn AND into OR."""
    t = task(r, agenda.lesson)
    if t is None:
        return
    req = t.request
    available = set(req.cases + req.past)
    rules = tuple(
        x
        for x in req.module.rules
        if x.child in available and set(x.parents) <= available
    )
    # Retain only derivations reachable from actual earlier work. No grades used.
    known = set(req.past)
    for _ in req.cases:
        known.update(x.child for x in rules if set(x.parents) <= known)
    rules = tuple(x for x in rules if set(x.parents) <= known)
    ids = known - set(req.past)
    if not ids or not (
        ids & (agenda.left - agenda.right)
        and ids & (agenda.right - agenda.left)
        and ids & agenda.left & agenda.right
    ):
        return
    # A bridge must actually connect the two content areas. A common
    # historical parent or a diagnostic comparison alone cannot qualify.
    reach = {i: {i} for i in ids}
    for x in rules:
        for i in ids.intersection(x.parents):
            reach[i].add(x.child)
            reach[x.child].add(i)
    for i in ids:
        for j in ids:
            if i in reach[j]:
                reach[j].update(reach[i])
    if not any(
        reach[i] & (agenda.left - agenda.right)
        and reach[i] & (agenda.right - agenda.left)
        for i in ids & agenda.left & agenda.right
    ):
        return
    index = [j for j, i in enumerate(req.cases) if i in ids]
    waves = tuple(t.waves[j] for j in index)
    if len(set(waves)) < 2:
        return
    contrasts = tuple(
        x for x in req.module.contrasts if x.child in ids and set(x.parents) <= ids
    )
    lesson = replace(req.module, rules=rules, contrasts=contrasts)
    return replace(
        t,
        request=replace(req, module=lesson, cases=lesson.cases),
        marks=tuple(t.marks[j] for j in index),
        waves=waves,
    )
