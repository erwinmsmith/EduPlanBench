"""Estimate teacher demonstrations and learner revisions before applying the skill graph."""

import re
from collections import defaultdict
from fractions import Fraction

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .fading import opening
from .followup_text import digits, number, words
from .worksheet import derive

OPERATIONS = {
    "+": ("add", "sum", "total", "plus", "combined", "altogether"),
    "-": ("subtract", "remove", "deduct", "minus", "difference", "left", "remaining"),
    "*": ("multiply", "times", "product", "double", "twice", "each"),
    "/": ("divide", "divided", "per", "half", "share", "equally"),
    "given": ("given", "stated", "initial", "started"),
}


def signals(case, exchange, k, semantics):
    title, op, *args = case["steps"][k]
    values = derive(case["steps"])
    focus = number(values[title])
    target = number(list(values.values())[-1])
    operands = [number(values[a] if isinstance(a, str) else a) for a in args]
    raw = case["draft"][k]
    initial = opening(case)[k]
    root = {
        "draft": initial,
        "op": op,
        "final": title == case["steps"][-1][0],
        "shared": sum(x == values[title] for x in values.values()) > 1,
    }
    try:
        previous = number(Fraction(str(raw).lstrip("!?")))
    except (ValueError, ZeroDivisionError):
        previous = None
    for label, text in zip(("ask", "reply"), exchange, strict=True):
        nums = digits(text)
        present = focus in nums
        parents = bool(operands) and all(a in nums for a in operands)
        attr = {
            "focus": present,
            "target": target in nums,
            "inputs": parents,
            "old": previous in nums,
            "input_focus": parents and present,
            "repeated": nums.count(focus) > 1,
            "last": bool(nums) and nums[-1] == focus,
            "only": nums == (focus,),
            "has_number": bool(nums),
            "last_target": bool(nums) and nums[-1] == target,
        }
        if semantics:
            tokens = set(words(text))
            active = bool(tokens.intersection(words(title)))
            s = text.lower().replace(",", "")
            equals = bool(
                re.search(
                    r"(?:=|equals?|is|are|have|has|get|be|makes?|gives?)\s*\$?"
                    + re.escape(focus)
                    + r"(?!\d|\.\d)",
                    s,
                )
            )
            symbol = {
                "*": r"[*×]|\d\s*x\s*\d",
                "/": "[/÷]",
                "-": "[-−]",
                "+": r"\+",
                "given": r"$^",
            }[op]
            relation = bool(tokens.intersection(OPERATIONS[op]) or re.search(symbol, s))
            attr.update(
                topic=active,
                role_value=active and present,
                relation=relation,
                relation_value=relation and present,
                statement=equals,
                formula=relation and parents,
                computed=equals and parents,
                asked="?" in s,
                questioned="?" in s and present,
                explicit="=" in s and present,
                disputed=bool(
                    tokens.intersection(
                        {"incorrect", "wrong", "mistake", "not", "instead", "forgot"}
                    )
                ),
                affirmation=bool(
                    tokens.intersection({"yes", "correct", "right", "exactly", "great"})
                ),
            )
        root.update({label + "_" + k: v for k, v in attr.items()})
    return root


def advance(dist, teacher, student):
    """Marginalize whether the teacher supplied the step, then the learner response."""
    nxt = defaultdict(float)
    for (status, seen), p in dist.items():
        for now, p1 in teacher.items():
            shown = seen or now == "show"
            for move, p2 in student.items():
                value = status if move == "keep" else move
                if move == "clear" and shown and status != "clear":
                    value = "transfer"
                nxt[value, shown] += p * p1 * p2
    return dict(nxt)


def decode(draft, stream, latest=False, extra=None):
    result = []
    state = {(draft, False): 1.0}
    for t, (teacher, student) in enumerate(stream):
        if latest:
            state = {(draft, False): 1.0}
        if extra == t:
            teacher = {"show": 1.0}
        state = advance(state, teacher, student)
        totals = defaultdict(float)
        for (status, _), p in state.items():
            totals[status] += p
        result.append(max(totals, key=totals.get))
    return result


def detector(data, events, semantics):
    rows = []
    for n, (j, _, s, case, _, _) in enumerate(data):
        for t, (shown, patch) in enumerate(events[n]):
            for k in range(len(case["steps"])):
                rows.append(
                    (
                        n,
                        j,
                        t,
                        k,
                        signals(case, s.turns[t], k, semantics),
                        "show" if k in shown else "none",
                        dict(patch).get(k, "keep"),
                    )
                )
    ids = np.asarray([r[1] for r in rows])
    pred = [[] for _ in rows]
    for j in sorted(set(ids)):
        train = np.flatnonzero(ids != j)
        test = np.flatnonzero(ids == j)
        v = DictVectorizer()
        x = v.fit_transform(rows[i][4] for i in train)
        z = v.transform(rows[i][4] for i in test)
        for y in (5, 6):
            clf = LogisticRegression(max_iter=1000).fit(x, [rows[i][y] for i in train])
            for i, p in zip(test, clf.predict_proba(z), strict=True):
                pred[i].append(dict(zip(clf.classes_, p, strict=True)))
    streams = defaultdict(list)
    for (n, _, _, k, *_), v in zip(rows, pred, strict=True):
        streams[n, k].append(v)
    return streams
