"""Problem-disjoint text policies on the same public exercise graphs and drafts."""

import re
from fractions import Fraction
from itertools import chain

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .fading import opening
from .worksheet import derive


def digits(text):
    return tuple(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def words(text):
    return re.findall("[a-z]+", text.lower())


def number(x):
    x = Fraction(*x) if isinstance(x, list) else Fraction(x)
    return str(x.numerator) if x.denominator == 1 else str(float(x))


def features(session, case, k, turn, mode):
    """The full official solution and the assessed starting draft are common.
    Prior annotated revisions and demonstrations never appear as model inputs.
    """
    title, op, *args = case["steps"][k]
    keys = derive(case["steps"])
    quantities = {number(keys[a] if isinstance(a, str) else a) for a in args}
    focus = number(keys[title])
    state = {
        "draft": opening(case)[k],
        "op": op,
        "final": k + 1 == len(keys),
        "given": op == "given",
        "parent": any(isinstance(x, str) for x in args),
    }

    def block(label, texts, lexical):
        nums = [digits(t) for t in texts]
        present = [focus in ns for ns in nums]
        state[label + "value"] = any(present)
        state[label + "parents"] = any(quantities <= set(ns) for ns in nums)
        state[label + "answer"] = any(session.target in ns for ns in nums)
        state[label + "hits"] = sum(present)
        state[label + "distinct"] = len(set(chain.from_iterable(nums)))
        if lexical:
            tokens = [words(t) for t in texts]
            state[label + "topic"] = any(set(words(title)) & set(z) for z in tokens)
            state[label + "both"] = any(
                ok and bool(set(words(title)) & set(z))
                for z, ok in zip(tokens, present, strict=True)
            )
            state.update(
                {label + "term_" + w: True for w in set(chain.from_iterable(tokens))}
            )

    prompts, replies = zip(*session.turns[: turn + 1], strict=True)
    if mode not in (
        "latest",
        "numbers_latest",
        "teacher",
        "numbers",
        "full",
        "teacher_latest",
    ):
        raise ValueError(mode)
    lex = not mode.startswith("numbers")
    block("prompt_", prompts[-1:], lex)
    if mode != "teacher":
        block("reply_", replies[-1:], lex)
    if mode not in ("latest", "numbers_latest"):
        block("earlier_teacher_", prompts[:-1], lex)
    if mode in ("full", "numbers"):
        block("earlier_student_", replies[:-1], lex)
        first = next(
            (
                role
                for a, b in zip(prompts, replies, strict=True)
                for role, txt in (("teacher", a), ("student", b))
                if focus in digits(txt)
            ),
            "none",
        )
        state["first"] = first
    return state


def fit_predict(data, truth):
    """Estimate each node's next activity, then apply prerequisite constraints."""
    rows = [
        (n, j, t, k)
        for n, (j, _, s, c, _, _) in enumerate(data)
        for t in range(len(s.turns))
        for k in range(len(c["steps"]))
    ]
    target = np.array([truth[n][t][k] for n, j, t, k in rows])
    group = np.array([j for n, j, t, k in rows])
    all_results = [{} for _ in data]
    for mode in (
        "latest",
        "teacher",
        "numbers_latest",
        "numbers",
        "teacher_latest",
        "full",
    ):
        features_by_row = [
            features(data[n][2], data[n][3], k, t, mode) for n, j, t, k in rows
        ]
        estimates = np.empty(len(rows), dtype=object)
        for problem in sorted(set(group)):
            train = np.flatnonzero(group != problem)
            test = np.flatnonzero(group == problem)
            v = DictVectorizer()
            text = v.fit_transform(features_by_row[i] for i in train)
            model = LogisticRegression(max_iter=1000).fit(text, target[train])
            estimates[test] = model.predict(
                v.transform(features_by_row[i] for i in test)
            )
        for n, (_, _, s, _, _, _) in enumerate(data):
            all_results[n][mode] = [[] for _ in s.turns]
        for (n, j, t, k), x in zip(rows, estimates, strict=True):
            all_results[n][mode][t].append(x)
    return all_results
