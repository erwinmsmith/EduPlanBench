"""Prove rate and repeated-quantity identities for the independent lesson grader."""

from fractions import Fraction
from functools import lru_cache

from .calculations import evaluate
from .response_sheet import equivalent, unfold


def combine(base, change, sign):
    """Recognize a percentage change only on the *same* underlying expression."""
    if not isinstance(change, tuple) or change[0] != "*":
        return None
    for x, scale in ((change[1], change[2]), (change[2], change[1])):
        if isinstance(scale, Fraction) and 0 < scale < 1 and equivalent(x, base):
            return ("*", base, 1 + sign * scale)
    return None


def reduce_scales(tree):
    """Remove neutral factors and represent unit rates and doubles consistently."""
    if not isinstance(tree, tuple):
        return tree
    op, a, b = tree
    a, b = reduce_scales(a), reduce_scales(b)
    if op == "*":
        if a == 1:
            return b
        if b == 1:
            return a
    if op == "/":
        if b == 1:
            return a
        if isinstance(a, Fraction) and b == 100:
            return a / 100
        if isinstance(b, tuple) and b[0] == "/" and b[1] == 1:
            return ("*", a, b[2])
    if op in ("+", "-"):
        if op == "+" and equivalent(a, b):
            return ("*", a, Fraction(2))
        if a == 1 and isinstance(b, Fraction) and 0 < b < 1:
            return 1 + b if op == "+" else 1 - b
        combined = combine(a, b, 1 if op == "+" else -1)
        if combined is None and op == "+":
            combined = combine(b, a, 1)
        if combined is not None:
            return combined
    return op, a, b


@lru_cache
def method_matches(proposed, reference):
    """Do not simplify terms to a common numerical answer."""
    if equivalent(proposed, reference):
        return True
    if evaluate(proposed) != evaluate(reference):
        return False
    return equivalent(reduce_scales(proposed), reduce_scales(reference))


def role(plan, k, reference):
    proposal = unfold(plan, k)
    matches = [
        j
        for j in range(len(reference.nodes))
        if method_matches(proposal, unfold(reference, j))
    ]
    return matches[0] if len(matches) == 1 else None
