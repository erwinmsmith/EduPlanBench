"""Match a student's actual working to the quantity being discussed in MathDial."""

import re
from collections import Counter
from functools import lru_cache

from .calculations import Slot, evaluate, leaves, replace
from .quantity_return import (
    ASSERT,
    DENIAL,
    SPLIT,
    amounts,
    denied,
    named,
    words,
)
from .response_sheet import Submission, submissions
from .solution_board import paths
from .solution_equivalence import method_matches
from .workshop_public import calculations


@lru_cache
def roles(plan, tree):
    """Permit equivalent expressions and partial derivations through the graph."""
    mapping = {Slot(i): n.stated for i, n in enumerate(plan.nodes)}
    matches = set()
    for k in range(len(plan.nodes)):
        for term, needed in paths(plan, k):
            if method_matches(tree, replace(term, mapping)):
                matches.add((k, tuple(sorted(needed))))
    if len({k for k, _ in matches}) == 1:
        direct = [p for p in matches if not p[1]]
        if direct or len(matches) == 1:
            return direct[0] if direct else next(iter(matches))
    return None


def flat(tree, pair, sign=1):
    if isinstance(tree, tuple) and tree[0] in pair:
        op, a, b = tree
        yield from flat(a, pair, sign)
        yield from flat(b, pair, sign if op == pair[0] else -sign)
    else:
        yield sign, tree


def regroup(original, submitted):
    """Prove a single implicit group using signed terms from the textbook.

    For instance 50 - 31 is admissible for 50 - 3 - 21 - 7. A teacher must
    reconstruct 3 + 21 + 7. An unrelated 42 - 23 also equals 19 but fails.
    """
    if not isinstance(original, tuple) or not isinstance(submitted, tuple):
        return
    pair = ("+", "-") if original[0] in "+-" else ("*", "/")
    if submitted[0] not in pair:
        return
    terms = list(flat(original, pair))
    seen = list(flat(submitted, pair))
    common = Counter(terms) & Counter(seen)
    if not any(x and (pair[0] == "+" or x != 1) for sign, x in common):
        return
    for part in common.elements():
        terms.remove(part)
        seen.remove(part)
    if len(terms) < 2 or len(seen) != 1:
        return
    sign, amount = seen[0]
    if isinstance(amount, tuple) or amount == 0:
        return
    parts = sorted(((sign * s, x) for s, x in terms), key=lambda t: -t[0])
    if parts[0][0] < 0:
        return
    expr = parts[0][1]
    for s, term in parts[1:]:
        expr = (pair[0 if s > 0 else 1], expr, term)
    if evaluate(expr) == amount:
        return expr, amount


@lru_cache
def grouping(plan, tree):
    mapping = {Slot(i): n.stated for i, n in enumerate(plan.nodes)}
    options = set()
    for k in range(len(plan.nodes)):
        if evaluate(tree) != plan.nodes[k].stated:
            continue
        for term, needed in paths(plan, k):
            proof = regroup(replace(term, mapping), tree)
            if proof:
                options.add((k, tuple(sorted(needed)), proof))
    # Several expansions of the same missing quantity can be sound.
    # Prefer the local identity involving the fewest operands to demonstrate.
    if len({k for k, _, _ in options}) == 1:
        cost = min(len(list(leaves(expr))) for k, deps, (expr, v) in options)
        local = [x for x in options if len(list(leaves(x[2][0]))) == cost]
        if len(local) == 1:
            return local[0]
    return None


def question_words(question):
    """Remove an introductory condition before the requested subject."""
    lines = [
        s
        for s in SPLIT.split(question)
        if "?" in s or re.search(r"\b(?:calculate|determine|find)\b", s, re.IGNORECASE)
    ]
    if not lines:
        return set()
    text = re.split(
        r"\b(?:how many|how much|what|calculate|determine|find)\b",
        lines[-1],
        flags=re.IGNORECASE,
    )[-1]
    return words(text)


def conclusion(plan, problem, answer):
    """Recognize a stated quantity through its subject or its explicit role.

    A restatement of a disclosed amount is recorded separately as guided work.
    A bare number does not identify a subject or establish a method.
    """
    focus = question_words(problem)
    if not focus:
        return
    k = plan.final
    shared = focus & words(plan.nodes[k].line)
    unique = shared - set().union(*(words(x.line) for x in plan.nodes[:k]))
    for j, line in enumerate(SPLIT.split(answer)):
        if "?" in line or DENIAL.search(line):
            continue
        parts = re.split(
            r",(?!\d{3}\b)|;|\b(?:so|therefore|which means|giving me)\b",
            line,
            flags=re.IGNORECASE,
        )
        for i, clause in enumerate(parts):
            vals = amounts(clause)
            if len(vals) != 1 or "=" in clause:
                continue
            v = vals[0]
            if v in denied(answer):
                continue
            terms = words(clause)
            explicit = bool(
                re.search(
                    r"\b(?:final answer|answer to the problem)\b", clause, re.IGNORECASE
                )
            )
            # A direct statement can have a lexical verb ("18 people attended
            # the concert") instead of an arithmetic copula ("there are ...").
            across = bool(shared and focus <= terms)
            tied = named(plan, clause)
            if not (
                across
                or (
                    ASSERT.search(clause)
                    and (explicit or (unique & terms and tied == k))
                )
            ):
                continue
            if tied not in (None, k) or re.search(
                r"\b(?:if|maybe|perhaps|might|suppose)\b", clause, re.IGNORECASE
            ):
                continue
            if v == plan.nodes[k].stated:
                yield (j, i, clause.strip(), v)


def evidence(plan, problem, turns):
    """Advance the reader once per opened exchange. Keep all extensions attributable."""
    reader = submissions(plan, problem, turns)
    live = set()
    for n, (prompt, answer) in enumerate(turns, 1):
        removed, raw = next(reader)
        changes = raw.copy()
        # An attributed, substantive restatement after a disclosure can be
        # discussed by the teacher. It never fills an assigned blank.
        for k, s in raw.items():
            if s.outcome != "shown" or s.basis not in ("question", "name"):
                continue
            if (
                ASSERT.search(s.line)
                and named(plan, s.line) == k
                and not DENIAL.search(s.line)
                and s.value == plan.nodes[k].stated
            ):
                changes[k] = Submission(
                    n, k, s.value, s.line, s.position, "demonstrated", "returned"
                )
        for at, eq in calculations(answer):
            if not eq.accurate or eq.stated in denied(answer):
                continue
            match = roles(plan, eq.tree)
            if not match:
                continue
            k, _deps = match
            if k in removed or eq.stated != plan.nodes[k].stated:
                continue
            prev = changes.get(k)
            if prev and prev.outcome == "revise":
                continue
            basis = "demonstrated" if eq.stated in amounts(prompt) else "math"
            if (
                basis == "math"
                and prev
                and prev.basis == "math"
                and prev.outcome == "returned"
            ):
                continue
            changes[k] = Submission(
                n, k, eq.stated, eq.line, (n, *at), basis, "returned"
            )
        if plan.final not in changes and plan.final not in removed:
            for j, i, text, v in conclusion(plan, problem, answer):
                changes[plan.final] = Submission(
                    n,
                    plan.final,
                    v,
                    text,
                    (n, j, i, "context"),
                    "demonstrated" if v in amounts(prompt) else "context",
                    "returned",
                )
                break
        # Include extensions absent in the legacy reader in retraction checks.
        for value in denied(answer):
            candidates = {k for k in live if plan.nodes[k].stated == value}
            if len(candidates) == 1:
                removed.update(candidates)
        live.difference_update(removed)
        live.update(k for k, s in changes.items() if s.outcome == "returned")
        yield removed, changes
