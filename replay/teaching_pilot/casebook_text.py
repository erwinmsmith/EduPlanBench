"""Identify quantities asserted in a MathDial explanation, preserving their context."""

import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .calculations import NUM, clean, evaluate, literal
from .clinic_evidence import question_words
from .quantity_return import SPLIT, amounts, denied, words

# Keep units and the kind of comparison. A name alone cannot identify a claim.
UNIT = re.compile(
    r"\b(?:cent|dollar|pound|hour|minute|second|day|week|mile|meter|kilogram|liter|ounce|foot|feet|yard|kg|km|cm|percent|percentage)s?\b",
    re.IGNORECASE,
)
MARK = re.compile(
    r"\b(?:my (?:final )?answer|the (?:final )?answer|my result|the solution|in total|total of|altogether|in all|overall|therefore|finally|in the end)\b",
    re.IGNORECASE,
)
PREDICATE = re.compile(
    r"\b(?:is|are|were|was|has|have|had|spent|paid|will|can|would|could|left|needs?|gets?|got|give|gives|gave|bought|should|eats?|earns?|makes?|made|costs?|received|saved|ended|found|means|equals?|to get|to find|to obtain|for a total of)\b|=",
    re.IGNORECASE,
)
UNSURE = re.compile(
    r"\b(?:maybe|perhaps|might|guess|assume|assuming|suppose|instead of|rather than|incorrect|mistaken|wrong|isn't|wasn't|cannot)\b",
    re.IGNORECASE,
)
VALUE = re.compile(r"(?<![\w.])-?" + NUM + r"(?![\d%]|\.\d)")
REQUEST = re.compile(
    r"\b(?:how many|how much|what|calculate|determine|find)\b", re.IGNORECASE
)


def normalize(terms):
    return frozenset(
        w.removesuffix("s")
        for w in terms
        if w
        not in {
            "which",
            "they",
            "then",
            "since",
            "way",
            "now",
            "said",
            "thus",
            "initial",
            "yes",
            "please",
            "solution",
            "think",
            "answer",
            "therefore",
            "finally",
            "sure",
            "right",
            "original",
            "really",
            "problem",
            "using",
            "used",
            "because",
            "understand",
        }
    )


def concepts(text):
    return normalize(words(text) | {m[0].casefold() for m in UNIT.finditer(text)})


@dataclass(frozen=True)
class Claim:
    sentence: int
    quote: str
    value: Fraction
    disclosed: bool
    reason: str


def last_amount(text):
    """Require the draft's explicit answer line, never the last incidental number."""
    lines = text.strip().splitlines()
    if not lines:
        return None
    s = clean(lines[-1]).removeprefix("####").strip()
    if re.fullmatch("-?" + NUM, s):
        return literal(s)
    return None


def result_span(text):
    """Read a proposed result, excluding inputs and incidental amounts."""
    # A frequency is a unit, not a multiplication with a missing factor.
    text = re.sub(
        r"\btimes (?=(?:a|an|each|per|every)\b)",
        "occurrences ",
        text,
        flags=re.IGNORECASE,
    )
    s = clean(text)
    m = list(VALUE.finditer(s))
    if not m:
        return
    x = m[-1]
    prefix, tail = s[: x.start()], s[x.end() :]
    if re.search(r"[-+*/] *$", prefix) or re.match(r"\s*[-+*/=]", tail):
        return
    if len(m) > 1:
        link = s[m[-2].end() : x.start()]
        if not (
            PREDICATE.search(link)
            or MARK.search(link)
            or re.search(r"\b(?:be|of|at|to|by)\s*$", link, re.IGNORECASE)
        ):
            return
        if re.search(
            r"\b(?:at|in|for|from|on|of|by|over|after|before|with|per)\s*$",
            link,
            re.IGNORECASE,
        ) and not MARK.search(link):
            return
    return literal(x[0])


@lru_cache
def topic_terms(question, plan, draft):
    focus = normalize(question_words(question))
    tail = REQUEST.split(question)[-1]
    subject = focus | normalize({m[0].casefold() for m in UNIT.finditer(tail)})
    name = concepts(plan.nodes[plan.final].line)
    earlier = set().union(*(concepts(n.line) for n in plan.nodes[: plan.final]))
    stated = last_amount(draft)
    clauses = [
        s
        for s in SPLIT.split(draft)
        if len(s.strip().split()) > 1 and stated is not None and stated in amounts(s)
    ]
    draft_focus = concepts(clauses[-1]) if clauses else set()
    return subject, name, earlier, draft_focus, stated


def claims(question, plan, draft, prompt, reply):
    """Classify the subject of a statement before comparing its proposed value."""
    subject, name, others, draft_terms, draft_value = topic_terms(question, plan, draft)
    requested = subject & (name | draft_terms) or subject
    disambiguators = requested - others
    target = plan.nodes[plan.final].stated
    for i, line in enumerate(SPLIT.split(reply)):
        line = line.strip()
        if not line or "?" in line or UNSURE.search(line) or denied(line):
            continue
        if not (PREDICATE.search(line) or MARK.search(line)):
            continue
        content = concepts(line)
        # A comparison has a direction and an entity. The unchanged
        # count of one participant cannot stand in for a difference.
        if re.search(
            r"\b(?:longer|more than|less than|fewer|difference)\b",
            REQUEST.split(question)[-1],
            re.IGNORECASE,
        ) and not (
            re.search(
                r"\b(?:more|less|longer|extra|fewer|difference|additional|than|remaining)\b",
                line,
                re.IGNORECASE,
            )
            or MARK.search(line)
        ):
            continue
        common = content & requested
        if not common:
            continue
        # The subject can be expressed by its distinguishing event,
        # the full requested phrase, or an explicit conclusion and its unit.
        if content & disambiguators:
            reason = "event"
        elif requested <= content and (len(requested) > 1 or MARK.search(line)):
            reason = "subject"
        elif MARK.search(line) and (common & name or common & draft_terms):
            reason = "conclusion"
        elif (
            common & name
            and common & draft_terms
            and REQUEST.search(prompt)
            and common & concepts(prompt)
        ):
            reason = "reply"
        else:
            continue
        # Remove a population restriction repeated from the question.
        # For instance "people younger than 30" does not propose 30 people.
        attributed = line
        for qualifier in re.finditer(
            r"\b(?:younger|older|taller|shorter) than \d+(?: years(?: old)?)?",
            line,
            re.IGNORECASE,
        ):
            if qualifier[0].lower() in question.lower():
                attributed = attributed.replace(qualifier[0], "")
        v = result_span(attributed)
        if v is None or v in denied(reply):
            continue
        disclosed = v in amounts(prompt)
        # The original answer file sometimes writes percentages as points.
        # Convert only an explicit percent in a question that requests a percent.
        if (
            v is not None
            and "%" in line
            and re.search(r"percent", question, re.IGNORECASE)
        ):
            points = VALUE.findall(clean(line))
            if points and points[-1].endswith("%") and v * 100 in (target, draft_value):
                v *= 100
                disclosed = disclosed or v in amounts(prompt)
        if v not in (target, draft_value) and (
            re.search(r"\b(?:my|the) (?:final )?answer is\b", line, re.IGNORECASE)
            or (requested <= content and content & disambiguators)
        ):
            # A clear competing position cancels an outstanding question.
            # An unfamiliar value does not itself authorize a correction.
            yield Claim(i, line, v, disclosed, "conflict")
        elif v == target:
            # An unverified calculation must never become a correct verbal
            # assertion via its right-hand side. Numeric collisions with known
            # givens, other quantities, and explicit tutor echoes stay unresolved.
            if "=" in line or v in amounts(question) or plan.run().count(v) != 1:
                if "=" in line and content & disambiguators and v != draft_value:
                    # A competing explicit result can invalidate an old claim
                    # even if the new derivation cannot be verified.
                    yield Claim(i, line, v, disclosed, "conflict")
                continue
            if re.search(
                r"\b(?:divid\w*|multipl\w*|subtract\w*|add(?:ing|ed)?)\b",
                line,
                re.IGNORECASE,
            ):
                continue
            yield Claim(i, line, v, disclosed, reason)
        elif v == draft_value and not disclosed and content & draft_terms:
            # Repeated intermediate quantities and givens are ambiguous.
            if (v in amounts(question) or v in plan.run()) and not (
                (MARK.search(line) or requested <= content) and content & disambiguators
            ):
                continue
            yield Claim(i, line, v, False, "draft")


def changed_quote(quote, reply):
    """Invalidate a restated conclusion even when neither value matches the key."""

    def frame(line):
        # Keep subject, period, units, comparison direction, and arithmetic.
        # Mask numeric literals to recognize a revised version of the quote.
        text = clean(line.casefold()).strip(" .!")
        text = re.sub(r"\(rounded [^()]*\)$", "", text)
        return " ".join(VALUE.sub("#", text).split())

    original = result_span(quote)
    if original is None:
        return False
    for line in SPLIT.split(reply):
        if "?" in line or UNSURE.search(line) or frame(quote) != frame(line):
            continue
        revised = result_span(line)
        if revised is not None and revised != original:
            return True
    return False


def spoken(reply):
    """Recover binary arithmetic where all inputs, operation and result are explicit."""
    for i, line in enumerate(SPLIT.split(reply)):
        if "?" in line or "=" in line or denied(line) or UNSURE.search(line):
            continue
        s = clean(line).lower()
        hits = list(VALUE.finditer(s))
        # Ignore the setting of a following passive operation, such as
        # "After 4 days, 60 miles divided by 3 is 20 miles".
        if len(hits) > 3 and re.search(
            r"\b(?:divided|multiplied) by\b",
            s[hits[-3].end() : hits[-2].start()],
        ):
            hits = hits[-3:]
        if len(hits) > 3:
            # A preceding subordinate clause may introduce an extra amount.
            boundary = s.rfind(",", 0, hits[-3].start())
            if boundary > hits[-4].end() - 1:
                s = s[boundary + 1 :]
                hits = list(VALUE.finditer(s))
        if len(hits) != 3:
            continue
        a, b, c = hits
        first = s[: a.start()]
        mid = s[a.end() : b.start()]
        last = s[b.end() : c.start()]
        if not re.search(
            r"\b(?:which|to|be|is|was|gives?|gave|got|are|for|equals?|leaves?|that|in total)\b",
            last,
        ):
            continue
        values = [literal(m[0]) for m in hits]
        x, y, v = values
        operations = set()
        if (
            re.search(r"\bdivid(?:e|ed|ing)\s*$", first)
            and re.search(r"\bby\b", mid)
            or re.search(r"\bdivided by\b", mid)
            or "/" in mid
        ):
            operations.add(("/", x, y))
        if (
            re.search(r"\bmultip(?:ly|lied|lying)\s*$", first)
            and re.search(r"\bby\b", mid)
            or re.search(r"\bmultiplied by\b", mid)
            or "*" in mid
            or (a[0].endswith("%") and re.search(r"\bof\b", mid))
        ):
            operations.add(("*", x, y))
        if re.search(r"\bsubtract(?:ed|ing)?\s*$", first) and re.search(
            r"\bfrom\b", mid
        ):
            operations.add(("-", y, x))
        if "-" in mid:
            operations.add(("-", x, y))
        if (
            "+" in mid
            or (
                re.search(r"\badd(?:ed|ing)?\s*$", first)
                and re.search(r"\b(?:to|and)\b", mid)
            )
            or (re.search(r"\band\b", mid) and "total of" in last)
        ):
            operations.add(("+", x, y))
        if len(operations) != 1:
            continue
        expr = operations.pop()
        if expr[0] == "/" and not expr[2]:
            continue
        if evaluate(expr) == v:
            yield i, line.strip(), expr, v


def rate_conflict(reference, statement):
    """Do not treat a per-meal amount as a per-day amount, for example."""

    def rates(line):
        return {
            s.casefold().removesuffix("s")
            for s in re.findall(r"\bper\s+(?:an?\s+)?([a-z]+)\b", line, re.IGNORECASE)
        }

    left, right = rates(reference), rates(statement)
    return bool(left and right and left.isdisjoint(right))


def inconsistent_ratio(problem, plan):
    """Report a reversed 'n times as many A as B' in a two-category total.

    The diagnostic never selects an episode or changes a grade. It checks
    the directed statement, a known count and a matching total question.
    """
    text = " ".join(problem.lower().split())
    relation = re.search(r"\b(\w+) times as many (\w+) as (\w+)\b", text)
    if not relation:
        return False
    quant, a, b = relation.groups()
    numerals = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
    ]
    if quant.isdigit():
        factor = int(quant)
    elif quant in numerals:
        factor = numerals.index(quant)
    else:
        return False
    if (
        factor <= 1
        or a == b
        or not re.search(rf"how many (?:{a} and {b}|{b} and {a})\b", text)
    ):
        return False
    given = re.search(rf"\bnumber of ({a}|{b}) is (\d+)\b", text)
    if not given:
        return False
    n = Fraction(given[2])
    low, high = n + n / factor, n + n * factor
    expected, reversed_total = (low, high) if given[1] == a else (high, low)
    return bool(
        expected != reversed_total and plan.nodes[plan.final].stated == reversed_total
    )
