"""Resolve references that the local arithmetic parser leaves as literals."""

import re
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

from .calculations import Slot, evaluate, leaves
from .clinic_evidence import flat
from .linked_practice import ancestors


def positions(tree, value, prefix=()):
    if not isinstance(tree, tuple):
        if tree == value:
            yield prefix
        return
    for i in (1, 2):
        yield from positions(tree[i], value, (*prefix, i))


def at(tree, path, term):
    if not path:
        return term
    i = path[0]
    result = list(tree)
    result[i] = at(tree[i], path[1:], term)
    return tuple(result)


def interchangeable(tree, paths):
    """Two positions are exchangeable only in the same signed sum or product."""
    if len(paths) == 1:
        return True
    while all(p and p[0] == paths[0][0] for p in paths):
        tree = tree[paths[0][0]]
        paths = [p[1:] for p in paths]
    family = ("+", "-") if tree[0] in "+-" else ("*", "/")
    marker = Slot(-1)
    for p in paths:
        tree = at(tree, p, marker)
    signed = [sign for sign, v in flat(tree, family) if v == marker]
    return len(signed) == len(paths) and len(set(signed)) == 1


def percent(node):
    return "%" in node.line or re.search(
        r"\bpercent(?:age)?\b", node.line, re.IGNORECASE
    )


def uses(nodes, source, value):
    """A rate may be recorded in percent units in one line and as a ratio in another."""
    for k in range(source + 1, len(nodes)):
        tree = nodes[k].tree
        for path in positions(tree, value):
            yield k, path, Slot(source)
        if not percent(nodes[source]):
            continue
        hundred = Fraction(100)
        if 1 < value < hundred:
            for path in positions(tree, value / hundred):
                yield k, path, ("/", Slot(source), hundred)
        if 0 < value < 1:
            for path in positions(tree, value * hundred):
                # x% as x/100 or (amount*x)/100 in the consuming expression.
                sub = tree
                for depth, i in enumerate(path):
                    if sub[0] == "/" and i == 1 and sub[2] == hundred:
                        if depth == len(path) - 1:
                            yield k, path[:depth], Slot(source)
                        elif sub[1][0] == "*" and depth == len(path) - 2:
                            other = sub[1][3 - path[-1]]
                            yield k, path[:depth], ("*", other, Slot(source))
                        break
                    sub = sub[i]


@lru_cache
def reconnect(lesson):
    """Bind an otherwise unused result to a unique later textbook operation.

    A literal can stand for a given or a previously derived quantity of equal
    size. Use a worked result once only if it has a single destination among
    later operations. Repeated occurrences must be interchangeable. Several
    otherwise unused producers of the same amount need separate input slots.
    This inference uses the exercise alone, before seeing any learner.
    """
    if lesson.final < 0:
        return lesson
    used = {p for links in lesson.parents for p in links}
    unused = defaultdict(list)
    for i, node in enumerate(lesson.nodes[: lesson.final]):
        if i not in used and node.stated:
            unused[node.stated].append(i)
    nodes = list(lesson.nodes)
    parents = list(lesson.parents)
    for value, sources in unused.items():
        # Consider all consumers, including intermediate results that have
        # not yet been connected to the endpoint.
        matches = [list(uses(nodes, i, value)) for i in sources]
        targets = {k for row in matches for k, path, term in row}
        if len(targets) != 1 or any(not row for row in matches):
            continue
        k = targets.pop()
        paths = [path for _, path, _ in matches[0]]
        if len(paths) < len(sources) or any(
            [p for _, p, _ in row] != paths for row in matches
        ):
            continue
        tree = nodes[k].tree
        if len(paths) > 1 and (
            any(not isinstance(x, Slot) for _, _, x in matches[0])
            or not interchangeable(tree, paths)
        ):
            continue
        for j, row in enumerate(matches):
            _, path, term = row[j]
            tree = at(tree, path, term)
        if evaluate(tree, lesson.run()) != nodes[k].stated:
            raise ValueError("Textbook calculation changed")
        nodes[k] = replace(nodes[k], tree=tree)
        parents[k] = tuple(
            sorted({v.index for v in leaves(tree) if isinstance(v, Slot)})
        )
    # An isolated worked aside can still be unrelated to the requested result.
    updated = replace(lesson, nodes=tuple(nodes), parents=tuple(parents))
    if (
        not set(ancestors(lesson)) <= set(ancestors(updated))
        or lesson.run() != updated.run()
    ):
        raise ValueError("Lost a textbook dependency")
    return updated
