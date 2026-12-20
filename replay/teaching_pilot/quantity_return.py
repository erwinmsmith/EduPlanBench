"""Follow quantities across explicit work, verbal claims and recorded teacher questions."""

import re
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache

from .automatic_tutor import infer_arithmetic
from .calculations import NUM, Slot, clean, equations, evaluate, leaves, literal
from .repair_stream import Entry, match

# Use distinctive terms of the specific worked solution. Common discourse
# words, generic arithmetical terms and pronouns do not identify a quantity.
_COMMON_WORDS = (
    "a an the and as it of is are be has have had that he she they our their his "
    "her each in on its them or with at by per this then my me did will can how "
    "what there now here these those i am we for to after from before do does would "
    "could should all left so get got answer result was were number many much more "
    "than about first last second total amount together altogether add added adding "
    "multiply times divided divide minus plus equals equal value correct think need "
    "find just not if out into take us up subtract calculate gives give costs cost "
    "makes make made spent spend days day time dollars dollar money one two three "
    "four five six seven eight nine ten zero some another same also only still when "
    "other remaining"
)
FUNCTION = frozenset(_COMMON_WORDS.split())
SPLIT = re.compile(r"\n+|(?<=[?!;])\s+|(?<=\.)\s+(?!\d+\.)")
ASSERT = re.compile(
    r"\b(?:is|was|would be|will be|are|were|has|had|have|gets?|got|gives?|equals?|makes?|made|costs?|spent|paid|needs?|there are|buys?|bought|left|remaining|altogether|in total|in all|comes to)\b",
    re.IGNORECASE,
)
DENIAL = re.compile(
    r"\b(?:not|never|wrong|incorrect|isn't|wasn't|doesn't|don't|shouldn't|instead of|rather than)\b",
    re.IGNORECASE,
)
ASK = re.compile(
    r"\b(?:how many|how much|what|calculate|find|work out|determine)\b", re.IGNORECASE
)
NUM_RE = re.compile(r"(?<![\w.])-?" + NUM + r"(?![\d%]|\.\d)")


def amounts(text):
    return tuple(literal(x) for x in NUM_RE.findall(clean(text)))


def words(text):
    return {
        w
        for w in re.findall(r"[a-z]+", text.casefold())
        if len(w) > 1 and w not in FUNCTION
    }


@dataclass(frozen=True)
class Amount:
    stated: Fraction
    line: str
    tree: None = None


@dataclass(frozen=True)
class Evidence(Entry):
    basis: str
    mentioned: bool


@lru_cache
def terms(lesson):
    names = [words(eq.line) for eq in lesson.nodes]
    counts = Counter(w for row in names for w in row)
    return tuple(frozenset(w for w in row if counts[w] == 1) for row in names)


def named(lesson, text):
    content = words(text)
    hits = [k for k, keys in enumerate(terms(lesson)) if keys & content]
    return hits[0] if len(hits) == 1 else None


def align(lesson, eq, at, history):
    """A student can return to a value even after correcting it in between."""
    observed = set(leaves(eq.tree))
    sources = {}
    for earlier in history.values():
        if earlier.calc.stated in observed:
            sources.setdefault(earlier.step, {})[earlier.calc.stated] = earlier
    return match(lesson, eq, at, {}, alternatives=sources)


def question_step(lesson, prompt, history):
    """Do not assign an unrelated bare answer to the teacher's last number."""
    if not prompt:
        return None
    request = next(
        (s for s in reversed(SPLIT.split(prompt)) if "?" in s or ASK.search(s)), None
    )
    if not request:
        return None
    # Parse an unfinished computation only as a question. The synthetic RHS
    # is never used as evidence for the student or the teacher.
    if "=" not in request:
        query = list(equations(request.rstrip(" ?.") + " = 0"))
        if len(query) == 1:
            e = align(lesson, query[0], (), history)
            if e and e.kind != "rebuild":
                return e.step
    return named(lesson, request)


NEGATED_NUMBER = re.compile(
    r"(?:\bnot|\bisn't|\bwasn't|\btake back)\s+(-?" + NUM + r")(?!\d|\.\d)|"
    r"(?<![\d.])(-?" + NUM + r")\s+(?:is|was)\s+(?:incorrect|wrong)\b",
    re.IGNORECASE,
)


def denied(line):
    """A number rejected explicitly is not a new positive answer."""
    text = clean(line).replace("’", "'")
    return {literal(m[1] or m[2]) for m in NEGATED_NUMBER.finditer(text)}


def withdrawals(lesson, reply, prior):
    """Only retract a previously submitted amount with one unambiguous referent."""
    for line in SPLIT.split(reply):
        rejected = denied(line)
        if not rejected:
            continue
        focus = named(lesson, line)
        for value in rejected:
            keys = {
                e.step
                for e in prior
                if e.calc.stated == value and (focus is None or focus == e.step)
            }
            if len(keys) == 1:
                yield keys.pop(), value


def clause_calculations(line):
    row = clean(line)
    if "=" not in row:
        row = re.sub(
            r"(?<=[\d)%])\s+(?:is|equals|gives|makes|to get|which is)\s+(?=[.\d])",
            " = ",
            row,
            flags=re.IGNORECASE,
        )
    for eq in equations(row):
        if eq.stated not in denied(line):
            yield replace(eq, line=line)


def verbal(lesson, question, line, prompt, focus, reply_only, numeric):
    # A claim contains one asserted amount. Negated, proposed or compound
    # expressions stay unresolved. The amount alone never proves a method.
    vals = amounts(line)
    if (
        len(vals) != 1
        or "=" in line
        or "?" in line
        or DENIAL.search(line)
        or denied(line)
    ):
        return None
    value = vals[0]
    targets = [k for k, node in enumerate(lesson.nodes) if node.stated == value]
    if numeric:
        if len(targets) == 1:
            return targets[0], "amount"
        return None
    key = named(lesson, line)
    if key is not None and focus is not None and key != focus and reply_only:
        return None
    if reply_only and focus is not None:
        if value != lesson.nodes[focus].stated and (
            targets
            or value in amounts(question)
            or value in tuple(leaves(lesson.nodes[focus].tree))
        ):
            return None
        return focus, "question"
    if not ASSERT.search(line) or key is None:
        return None
    if value == lesson.nodes[key].stated:
        return key, "name"
    # A non-reference value needs corroboration of the topic. A different
    # quantity already stated in the problem is especially ambiguous.
    if value in amounts(question) or targets:
        return None
    if key == focus and words(line) & words(prompt) & terms(lesson)[key]:
        return key, "name"
    return None


def components(tree):
    if not isinstance(tree, tuple):
        yield tree
        return
    for x in tree[1:]:
        yield evaluate(x)
        if isinstance(x, tuple):
            yield from components(x)


def read(lesson, question, t, prompt, reply, history, *, numeric=False, allowed=None):
    """One pass with access only to earlier student evidence and the current exchange."""
    seen = set(amounts(prompt))
    focus = None if numeric else question_step(lesson, prompt, history)
    only = len(amounts(reply)) == 1
    for i, line in enumerate(SPLIT.split(reply)):
        parsed = list(clause_calculations(line))
        if parsed:
            for n, raw in enumerate(parsed):
                at = t, i, n
                if allowed is not None and at not in allowed:
                    continue
                eq = infer_arithmetic(lesson, raw) if numeric else raw
                if not eq:
                    continue
                e = align(lesson, eq, at, history)
                if e:
                    mentioned = eq.stated in seen
                    kind = "guided" if mentioned and e.kind == "reuse" else e.kind
                    event = Evidence(e.step, at, eq, kind, e.carried, "math", mentioned)
                elif not numeric and (key := named(lesson, line)) is not None:
                    # A method with different inputs can express the same
                    # quantity. Do not invent links for incompatible givens.
                    required = Counter(
                        lesson.nodes[x.index].stated if isinstance(x, Slot) else x
                        for x in leaves(lesson.nodes[key].tree)
                    )
                    if (
                        len(parsed) != 1
                        or required - Counter(components(eq.tree))
                        or (
                            eq.stated != lesson.nodes[key].stated
                            and (
                                eq.stated in amounts(question)
                                or eq.stated in lesson.run()
                            )
                        )
                    ):
                        continue
                    kind = (
                        "justify"
                        if eq.stated == lesson.nodes[key].stated
                        else "inspect"
                    )
                    event = Evidence(
                        key, at, eq, kind, (), "alternative", eq.stated in seen
                    )
                else:
                    continue
                history[event.at] = event
                yield event
            continue
        for n, clause in enumerate(
            re.split(r",\s+|\s+(?:but|so|and)\s+", line, flags=re.IGNORECASE)
        ):
            if allowed is not None and (t, i, n) not in allowed:
                continue
            anchor = verbal(lesson, question, clause, prompt, focus, only, numeric)
            if anchor is None:
                continue
            key, basis = anchor
            val = amounts(clause)[0]
            kind = "justify" if val == lesson.nodes[key].stated else "inspect"
            event = Evidence(
                key,
                (t, i, n),
                Amount(val, clause.strip()),
                kind,
                (),
                basis,
                val in seen,
            )
            history[event.at] = event
            yield event


def exchanges(record, lesson):
    history = {}
    yield tuple(read(lesson, record.problem, 0, "", record.draft, history))
    for t, (prompt, reply) in enumerate(record.turns, 1):
        yield tuple(read(lesson, record.problem, t, prompt, reply, history))
