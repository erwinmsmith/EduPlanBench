"""Check an authored application as a function of a learner's work."""

import re
from collections import Counter
from fractions import Fraction

from .calculations import Slot, evaluate, leaves, literal, replace
from .inquiry_work import isolate

X = Slot(0)
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)%?"
ANSWER = re.compile(r"-?(?:" + NUMBER + r"|\d+/\d+)")
TOKEN = re.compile(NUMBER + r"|[x()+*/-]")


def amount(s):
    if not ANSWER.fullmatch(s.strip()):
        raise ValueError("Expected a number or fraction")
    return literal(s.strip())


def expression(s):
    """Parse exactly the documented arithmetic grammar without evaluating code."""
    tokens = TOKEN.findall(s)
    if not tokens or "".join(tokens) != re.sub(r"\s+", "", s):
        raise ValueError("Invalid characters")
    pos = 0

    def term(minimum):
        nonlocal pos
        if pos == len(tokens):
            raise ValueError("Missing input")
        token = tokens[pos]
        pos += 1
        if token == "(":
            a = term(0)
            if pos == len(tokens) or tokens[pos] != ")":
                raise ValueError("Unclosed parenthesis")
            pos += 1
        elif token == "x":
            a = X
        elif token == "-" and pos < len(tokens):
            a = -literal(tokens[pos])
            pos += 1
        else:
            a = literal(token)
        while pos < len(tokens) and tokens[pos] != ")":
            op = tokens[pos]
            if op not in ("+", "-", "*", "/"):
                raise ValueError("Missing operation")
            power = 1 if op in ("+", "-") else 2
            if power < minimum:
                break
            pos += 1
            a = (op, a, term(power + 1))
        return a

    tree = term(0)
    if pos != len(tokens) or not isinstance(tree, tuple):
        raise ValueError("Expected a calculation")
    return tree


def method(tree):
    """Allow reassociation of sums and products without discarding operands."""
    if not isinstance(tree, tuple):
        return tree
    op = tree[0]
    family = ("+", "-") if op in ("+", "-") else ("*", "/")

    def collect(a, sign):
        if isinstance(a, tuple) and a[0] in family:
            yield from collect(a[1], sign)
            yield from collect(a[2], sign if a[0] == family[0] else -sign)
        else:
            yield (sign, method(a))

    return family[0], tuple(sorted(collect(tree, 1), key=repr))


def relation(lesson, p, k, start):
    """The missing quantity as a function of the checked learner quantity."""
    known = {Slot(h): lesson.nodes[h].stated for h in lesson.parents[k] if h != p}
    tree = replace(lesson.nodes[k].tree, known)
    if start == p:
        return replace(tree, {Slot(p): X})
    if start != k:
        raise ValueError("Invalid endpoint")
    # Invert one operation at a time. The ordinary numeric inverse checks
    # non-uniqueness first, including zero divided by an unknown.
    if isolate(tree, Slot(p), lesson.nodes[k].stated) is None:
        return None
    value = X
    while tree != Slot(p):
        op, a, b = tree
        left = Slot(p) in leaves(a)
        tree, c = (a, b) if left else (b, a)
        if op == "+":
            value = ("-", value, c)
        elif op == "-":
            value = ("+", value, c) if left else ("-", c, value)
        elif op == "*":
            value = ("/", value, c)
        else:
            value = ("*", value, c) if left else ("/", c, value)
    return value


def transform(tree):
    """Exact coefficients for (a*x+b)/(c*x+d) with a single live x."""
    if list(leaves(tree)).count(X) != 1:
        raise ValueError("Use the checked quantity exactly once")

    def visit(t):
        if t == X:
            return Fraction(1), Fraction(0), Fraction(0), Fraction(1)
        op, left, right = t
        first = X in leaves(left)
        arg, constant = (left, right) if first else (right, left)
        n = evaluate(constant)
        a, b, c, d = visit(arg)
        if op == "+":
            return a + n * c, b + n * d, c, d
        if op == "-":
            if first:
                return a - n * c, b - n * d, c, d
            return n * c - a, n * d - b, c, d
        if op == "*":
            return a * n, b * n, c, d
        if first:
            return a, b, c * n, d * n
        return c * n, d * n, a, b

    a, b, c, d = visit(tree)
    if a * d == b * c:
        raise ValueError("Dependence cancels or division is undefined")
    scale = next(v for v in (a, b, c, d) if v)
    return tuple(v / scale for v in (a, b, c, d))


def full_setup(lesson, k):
    return replace(
        lesson.nodes[k].tree,
        {Slot(h): lesson.nodes[h].stated for h in lesson.parents[k]},
    )


def traceable(tree, lesson, k):
    """Check the cited calculation, including legitimate expansion of prior inputs."""
    known = {}
    for h in range(k):
        pattern = method(full_setup(lesson, h))
        known[pattern] = lesson.nodes[h].stated

    def shorten(t, root=False):
        if not isinstance(t, tuple):
            return t
        item = (t[0], shorten(t[1]), shorten(t[2]))
        return item if root else known.get(method(item), item)

    want = full_setup(lesson, k)
    return (
        X not in leaves(tree)
        and evaluate(tree) == lesson.nodes[k].stated
        and (
            method(tree) == method(want) or method(shorten(tree, True)) == method(want)
        )
    )


def transfer_shape(tree):
    """Identify the path from the checked input to the result, retaining sidedness."""
    if tree == X:
        return ("variable",)
    if not isinstance(tree, tuple):
        return ("parameter",)
    op = tree[0]
    a, b = transfer_shape(tree[1]), transfer_shape(tree[2])
    if op in ("+", "*") and a > b:
        a, b = b, a
    return op, a, b


def instantiate(source, target):
    """Reuse the earlier exercise operations with new constants, never the old answer."""
    if transfer_shape(source) != transfer_shape(target):
        raise ValueError("Different relationship")
    if not isinstance(source, tuple):
        return target
    op, a, b = source
    _, x, y = target
    if transfer_shape(a) != transfer_shape(x):
        x, y = y, x
    return op, instantiate(a, x), instantiate(b, y)


def subtotal(setup, target):
    """Factor an actual learner subtotal out of a larger sum or product.

    Reassociation and side of subtraction/division matter. A repeated
    amount alone never suffices. Require a proper subset of the operands.
    """
    family, pieces = method(setup)
    group, whole = method(target)
    if family != group or len(pieces) >= len(whole):
        return None

    def decode(part):
        if not isinstance(part, tuple):
            return part
        f, args = part
        return combine(f, [(s, decode(a)) for s, a in args])

    def combine(f, items):
        positive = [a for s, a in items if s == 1]
        negative = [a for s, a in items if s == -1]
        if not positive:
            return None
        tree = positive[0]
        for arg in positive[1:]:
            tree = f, tree, arg
        for arg in negative:
            tree = ("-" if f == "+" else "/"), tree, arg
        return tree

    candidates = []
    for sense in (1, -1):
        take = Counter((s * sense, v) for s, v in pieces)
        if take - Counter(whole):
            continue
        left = list((Counter(whole) - take).elements())
        tree = combine(group, [(sense, X)] + [(s, decode(v)) for s, v in left])
        if tree is not None:
            candidates.append(tree)
    if len(candidates) != 1:
        return None
    try:
        transform(candidates[0])
        if evaluate(candidates[0], {0: evaluate(setup)}) == evaluate(target):
            return candidates[0]
    except (ZeroDivisionError, ValueError):
        pass
    return None


def grounded(tree, expected, lesson, k):
    """Preserve the problem operands. Identity padding and invented offsets fail."""
    if transform(tree) != transform(expected):
        return False
    known = {method(full_setup(lesson, h)): lesson.nodes[h].stated for h in range(k)}

    def bindings(t):
        if not isinstance(t, tuple):
            return [t]
        results = []
        for a in bindings(t[1]):
            for b in bindings(t[2]):
                v = (t[0], a, b)
                results.append(v)
                if method(v) in known:
                    results.append(known[method(v)])
        return results

    if method(tree) == method(expected):
        return True
    if len(list(leaves(tree))) > sum(len(list(leaves(n.tree))) for n in lesson.nodes):
        return False
    for item in bindings(tree):
        if method(item) == method(expected):
            return True
        if not isinstance(item, tuple):
            continue
        # A scale and its reciprocal express the same operand role.
        if sorted([item[0], expected[0]]) == ["*", "/"] and all(
            len(list(leaves(z))) == 2 and (z[0] == "*" or z[1] == X)
            for z in [item, expected]
        ):
            return True
    return False
