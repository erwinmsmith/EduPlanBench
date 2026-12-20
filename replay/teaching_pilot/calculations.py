"""Compile explicit arithmetic in native MathDial records without a label file."""

import itertools
import operator
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
NUM = r"(?:\d+(?:\.\d+)?|\.\d+)%?"
TOK = re.compile(NUM + r"|[()+*/-]")
RESULT = re.compile(r"\s*(-?" + NUM + r")(?![\d%]|\.\d)")
ARITH = re.compile(r"(?:\d|\s|[.%()+*/-])+$")


@dataclass(frozen=True)
class Slot:
    index: int


def clean(s):
    s = s.translate(
        str.maketrans(
            {
                "−": "-",
                "–": "-",
                "÷": "/",
                "×": "*",
                "$": "",
                "£": "",
                "€": "",
                "＝": "=",
            }
        )
    )
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"(?<=\d)(?=\(\d)", "*", s)
    s = re.sub(r"(?<=[a-zA-Z])\s+[xX]\s+(?=[(.\d])", " * ", s)
    s = re.sub(r"(?<=[\d)%])\s*[xX]\s*(?=[(.\d])", "*", s)
    s = re.sub(r"\b(?:times|multiplied by)\b", "*", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdivided by\b", "/", s, flags=re.IGNORECASE)
    s = re.sub(r"\bplus\b", "+", s, flags=re.IGNORECASE)
    s = re.sub(r"\bminus\b", "-", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)\s+%", "%", s)
    return s


def literal(x):
    return Fraction(x[:-1]) / 100 if x.endswith("%") else Fraction(x)


def evaluate(term, values=()):
    if isinstance(term, Slot):
        return values[term.index]
    if isinstance(term, Fraction):
        return term
    op, a, b = term
    return OPS[op](evaluate(a, values), evaluate(b, values))


def leaves(term):
    if not isinstance(term, tuple):
        yield term
    else:
        yield from leaves(term[1])
        yield from leaves(term[2])


def replace(term, bindings):
    if not isinstance(term, tuple):
        return bindings.get(term, term)
    op, a, b = term
    return op, replace(a, bindings), replace(b, bindings)


def canonical(term):
    """Allow swaps only within commutative calculations. Preserve operand multiplicity."""
    if not isinstance(term, tuple):
        return term
    op, a, b = term
    a, b = canonical(a), canonical(b)
    if op in ("+", "*") and repr(a) > repr(b):
        a, b = b, a
    return op, a, b


def render(term):
    if isinstance(term, Slot):
        return f"[{term.index + 1}]"
    if isinstance(term, Fraction):
        # Decimal literals and percentages are exact terminating rationals.
        num, den = term.numerator, term.denominator
        twos = fives = 0
        while den % 2 == 0:
            den //= 2
            twos += 1
        while den % 5 == 0:
            den //= 5
            fives += 1
        if den != 1:
            return f"({term})"
        places = max(twos, fives)
        if not places:
            return str(num)
        digits = str(abs(num) * 2 ** (places - twos) * 5 ** (places - fives)).zfill(
            places + 1
        )
        return ("-" if num < 0 else "") + digits[:-places] + "." + digits[-places:]
    op, a, b = term
    return f"({render(a)} {op} {render(b)})"


def expression(text):
    tokens = TOK.findall(text)
    if not tokens or "".join(tokens) != re.sub(r"\s+", "", text):
        raise ValueError(text)
    pos = 0

    def read(level):
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Incomplete term")
        token = tokens[pos]
        pos += 1
        if token == "(":
            a = read(0)
            if pos == len(tokens) or tokens[pos] != ")":
                raise ValueError("Unclosed expression")
            pos += 1
        elif token == "-" and pos < len(tokens) and re.fullmatch(NUM, tokens[pos]):
            a = -literal(tokens[pos])
            pos += 1
        else:
            a = literal(token)
        while pos < len(tokens) and tokens[pos] != ")":
            op = tokens[pos]
            if op not in OPS:
                raise ValueError("Missing operator")
            weight = 2 if op in ("*", "/") else 1
            if weight < level:
                break
            pos += 1
            a = op, a, read(weight + 1)
        return a

    tree = read(0)
    if pos != len(tokens) or not isinstance(tree, tuple):
        raise ValueError("Not a complete operation")
    return tree


@dataclass(frozen=True)
class Calculation:
    tree: tuple
    stated: Fraction
    line: str

    @property
    def accurate(self):
        return evaluate(self.tree) == self.stated


def equations(text):
    """Keep explicit calculations including a wrong RHS. Do not solve algebra,
    infer words as operands, evaluate code or discard a mismatched result."""
    for line in re.split(r"\n+|(?<=[?!;])\s+|(?<=\.)\s+(?=[A-Z])", text):
        if "=" not in line:
            continue
        row = clean(line)
        # Units attached to an operand before an explicit operator.
        # Preserve variables and unknown algebra. Drop spelled-out units on either
        # side only with an explicit numeric operator or equals sign following them.
        row = re.sub(
            r"(?<=[\d)%])\s*(?:[A-Za-z]{2,}(?:/[A-Za-z]{2,})*\b\s*)+(?=[=+*/)-]\s*[$.(\d])",
            " ",
            row,
        )
        row = re.sub(
            r"(?<=[\d)%])\s*(?:[A-Za-z]{2,}(?:/[A-Za-z]{2,})*\b\s*)+(?=\))", " ", row
        )
        parts = row.split("=")
        for lhs, rhs in itertools.pairwise(parts):
            m = ARITH.search(lhs)
            result = RESULT.match(rhs)
            if not m or not result:
                continue
            raw = m.group().strip()
            if raw.startswith(("-", "+", "/", "*")):
                continue
            if re.search(r"\d:$|[a-zA-Z]\d*$", lhs[: m.start()]) and (
                not m.group()[0].isspace()
            ):
                continue
            # Never take the arithmetic tail of an unresolved algebraic term.
            if re.search(r"(?:[+*/-]|\d[xX])\s*$", lhs[: m.start()]):
                continue
            tail = rhs[result.end() :].lstrip()
            if re.match(r"[+*/-]\s*[.(\d]|:\d", tail) or re.match(r"[a-zA-Z]\b", tail):
                continue
            try:
                eq = Calculation(expression(raw), literal(result[1]), line.strip())
                evaluate(eq.tree)
            except (ValueError, ZeroDivisionError):
                continue
            yield eq


@dataclass(frozen=True)
class Lesson:
    nodes: tuple
    parents: tuple
    final: int

    @property
    def linked(self):
        return self.final >= 0 and bool(self.parents[self.final])

    def run(self):
        values = []
        for node in self.nodes:
            values.append(evaluate(node.tree, values))
        return tuple(values)


@lru_cache
def compile_lesson(question, answer):
    """Link a computed result only if it has one prior producer and is not
    also an explicit given. Distinct equal-valued sources stay unbound."""
    lines = answer.strip().splitlines()
    if not lines:
        return Lesson((), (), -1)
    try:
        target = literal(clean(lines[-1]).strip().removeprefix("####").strip())
    except (ValueError, ZeroDivisionError):
        target = None
    givens = {literal(x) for x in re.findall(NUM, clean(question))}
    seen = defaultdict(list)
    nodes = []
    deps = []
    for eq in equations(answer):
        if not eq.accurate:
            continue
        values = list(leaves(eq.tree))
        binding = {
            q: Slot(seen[q][0])
            for q in values
            if q not in givens and len(seen[q]) == 1 and values.count(q) == 1
        }
        tree = replace(eq.tree, binding)
        deps.append(tuple(sorted(s.index for s in binding.values())))
        seen[eq.stated].append(len(nodes))
        nodes.append(Calculation(tree, eq.stated, eq.line))
    final = len(nodes) - 1 if nodes and nodes[-1].stated == target else -1
    return Lesson(tuple(nodes), tuple(deps), final)
