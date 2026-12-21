"""Operand-preserving proofs for composed MathDial exercises."""

from functools import lru_cache
from itertools import product

from .calculations import Slot, evaluate, leaves, replace
from .workshop_math import X, method, subtotal, transform


def signature(tree):
    """Signed sums of products with unevaluated, noncancelling input factors.

    Distribution duplicates an operand only if the other expression proves it.
    An inverse of a sum stays grouped. Never collapse arbitrary constant expressions
    or eliminate offsetting terms, which could disguise invented inputs.
    """

    def ordered(values):
        return tuple(sorted(values, key=repr))

    def expand(node):
        if node == X:
            return ((1, (("input",),)),)
        if not isinstance(node, tuple):
            return ((1, (("given", node),)),)
        family, parts = node
        if family == "+":
            return ordered(
                (sign * s, fs) for sign, child in parts for s, fs in expand(child)
            )
        result = [(1, ())]
        for sign, child in parts:
            right = expand(child)
            if sign < 0:
                if child != X and not isinstance(child, tuple) and child:
                    right = ((1, (("given", 1 / child),)),)
                else:
                    right = ((1, (("inverse", right),)),)
            result = [
                (a * b, ordered((*xs, *ys))) for a, xs in result for b, ys in right
            ]
        return ordered(result)

    return expand(method(tree))


def same(left, right):
    """Check symbolic equivalence, including dependence on the checked input."""
    if signature(left) != signature(right):
        return False
    if X not in leaves(right):
        return evaluate(left) == evaluate(right)
    try:
        transform(right)
    except (ValueError, ZeroDivisionError):
        return False
    return True


@lru_cache
def expansions(lesson, k):
    """A given can only expand into a derivation of that exact prerequisite."""
    deps = lesson.parents[k]
    result = {lesson.nodes[k].stated}
    for parts in product(*(expansions(lesson, j) for j in deps)):
        result.add(
            replace(
                lesson.nodes[k].tree, dict(zip(map(Slot, deps), parts, strict=True))
            )
        )
    return frozenset(result)


@lru_cache
def forward(lesson, start, target):
    """Express a goal through one specific earlier role, retaining other roles."""
    if target == start:
        return frozenset((X,))
    if target < start:
        return frozenset()
    parents = lesson.parents[target]
    paths = [forward(lesson, start, k) for k in parents]
    if not any(paths):
        return frozenset()
    result = set()
    for args in product(
        *(p or expansions(lesson, k) for k, p in zip(parents, paths, strict=True))
    ):
        mapping = dict(zip(map(Slot, parents), args, strict=True))
        tree = replace(lesson.nodes[target].tree, mapping)
        if list(leaves(tree)).count(X) != 1:
            continue
        try:
            transform(tree)
            if (
                evaluate(tree, {0: lesson.nodes[start].stated})
                == lesson.nodes[target].stated
            ):
                result.add(tree)
        except (ValueError, ZeroDivisionError):
            continue
    return frozenset(result)


def proves_source(lesson, k, tree):
    if X in leaves(tree):
        return False
    return any(isinstance(x, tuple) and same(tree, x) for x in expansions(lesson, k))


def proves_program(lesson, edge, tree):
    if X not in leaves(tree):
        return False
    if same(tree, edge.program) or any(
        same(z, edge.program) for z in contractions(lesson, edge, tree) if z != tree
    ):
        return True
    if edge.partial is not None:
        for target in expansions(lesson, edge.target):
            if isinstance(target, tuple):
                rest = subtotal(edge.partial, target)
                if rest is not None and same(tree, rest):
                    return True
        return False
    if edge.start >= edge.target:
        return False
    return any(same(tree, right) for right in forward(lesson, edge.start, edge.target))


def proves(lesson, edge, setup, program):
    """A matching output alone confers no credit."""
    source = (
        same(setup, edge.partial)
        if edge.partial is not None
        else proves_source(lesson, edge.start, setup)
    )
    return source and proves_program(lesson, edge, program)


def evidence(lesson, row, t, lookup):
    """Extend exact citation matching to equivalent student expressions."""
    from .quantity_return import Evidence

    indexed = {r.at: r for r in row}
    for position, (_, eq) in lookup.items():
        at = (t, *position)
        existing = indexed.get(at)
        if (
            existing
            and existing.basis == "math"
            and existing.kind in ("reuse", "guided", "recompute")
        ):
            continue
        try:
            roles = [
                k for k in range(len(lesson.nodes)) if proves_source(lesson, k, eq.tree)
            ]
        except (ValueError, ArithmeticError):
            continue
        if len(roles) != 1 or (existing and existing.step != roles[0]):
            continue
        kind = "reuse" if eq.accurate else "recompute"
        indexed[at] = Evidence(roles[0], at, eq, kind, (), "math", False)
    return tuple(indexed[k] for k in sorted(indexed))


def contractions(lesson, edge, node):
    """Some reference lines write a derived operand as a literal instead of a slot.

    Only contract an entire calculation with one independent earlier derivation.
    Do not turn arbitrary expressions that happen to have the same value into inputs.
    """
    if not isinstance(node, tuple):
        return {node}
    op, a, b = node
    variants = {
        (op, l, r)
        for l in contractions(lesson, edge, a)
        for r in contractions(lesson, edge, b)
    }
    if X in leaves(node):
        return variants
    related = {edge.start}
    for k in range(edge.target):
        if related.intersection(lesson.parents[k]):
            related.add(k)
    roles = [
        k
        for k in range(edge.target)
        if k not in related and proves_source(lesson, k, node)
    ]
    if len(roles) == 1:
        variants.add(lesson.nodes[roles[0]].stated)
    return variants
