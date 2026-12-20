"""Choose citations from past exchanges, then schedule interpretation and application."""

import itertools
import re
from collections import Counter, defaultdict
from functools import cache, lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from .calculations import Slot, canonical, clean, equations, leaves, replace
from .linked_practice import ancestors
from .quantity_return import amounts
from .reasoning_class import (
    MOVES,
    Workshop,
    dependencies,
    evidence_rows,
    exchange,
    neighbors,
    rounds,
    sentences,
)


def structure(lesson):
    """Ignore words, amounts and ordering of independent branches."""

    def shape(t):
        if isinstance(t, Slot):
            return ("ref", shape(lesson.nodes[t.index].tree))
        if not isinstance(t, tuple):
            return ("given",)
        op, a, b = t
        x, y = shape(a), shape(b)
        if op in ("+", "*") and x > y:
            x, y = y, x
        return (op, x, y)

    return shape(lesson.nodes[lesson.final].tree)


def split(data):
    evaluation = [t for t in data if t.bank]
    unseen = {structure(t.lesson) for t in evaluation if t.cases}
    train = [
        t for t in data if t.cases and not t.bank and structure(t.lesson) not in unseen
    ]
    return train, evaluation


@cache
def signature(text):
    tokens = re.findall(r"[a-z]+", text.lower())
    return (
        amounts(text),
        tuple(re.findall(r"[*/+=-]", clean(text))),
        set(tokens),
        set(itertools.pairwise(tokens)),
        {w[j : j + 3] for w in tokens for j in range(len(w) - 2)},
    )


@cache
def arithmetic(text):
    return tuple((canonical(e.tree), e.stated) for e in equations(text))


@cache
def bindings(text):
    # Separate the words governed by a relation from a bag of nearby words.
    # Keep lexical identities local to this exchange.
    parts = re.findall(r"[a-z]+|[0-9]+(?:[.][0-9]+)?|[,;.!?]", text.lower())
    roles = set()
    args = set()
    for j, (a, b) in enumerate(itertools.pairwise(parts)):
        if not b.isalpha():
            continue
        if a[0].isdigit():
            args.add((a, b))
        if a in ENGLISH_STOP_WORDS:
            obj = next((x for x in parts[j + 1 :] if x not in ENGLISH_STOP_WORDS), None)
            if obj and obj.isalpha():
                roles.add((a, obj))
    return roles, args


@lru_cache
def features_of(lesson, k):
    n = lesson.nodes[k]
    givens = tuple(
        lesson.nodes[x.index].stated if isinstance(x, Slot) else x
        for x in leaves(n.tree)
    )
    _, _, terms, pairs, grams = signature(n.line)
    peers = set().union(
        *(signature(node.line)[2] for j, node in enumerate(lesson.nodes) if j != k)
    )
    prior = set().union(
        *(signature(lesson.nodes[p].line)[2] for p in lesson.parents[k])
    )
    method = canonical(
        replace(n.tree, {Slot(j): lesson.nodes[j].stated for j in lesson.parents[k]})
    )
    return givens, terms, pairs, grams, terms - peers, prior, method


lemma = lru_cache(None)(PorterStemmer().stem)


@cache
def content(text):
    return {lemma(w) for w in signature(text)[2] if w not in ENGLISH_STOP_WORDS}


@lru_cache
def referents(lesson, k):
    own = content(lesson.nodes[k].line)
    other = set().union(
        *(content(n.line) for j, n in enumerate(lesson.nodes) if j != k)
    )
    return own - other


def signals(lesson, k, prompt, reply, t, end, language, problem):
    """Features are relations within this problem. No word or number identities."""
    if language not in ("full", "stems", "bag", "numbers"):
        raise ValueError("Unknown representation")
    n = lesson.nodes[k]
    base, terms, pairs, grams, distinct, prior, method = features_of(lesson, k)
    row = {
        "position": k,
        "final": k == lesson.final,
        "degree": len(lesson.parents[k]),
        "time": t,
        "remaining": end - t,
    }
    for side, text in (("q", prompt), ("a", reply)):
        nums, ops, names, bigrams, tris = signature(text)
        eqs = arithmetic(text)
        row[side + "method"] = any(x == method for x, _ in eqs)
        row[side + "exact"] = (method, n.stated) in eqs
        row[side + "stated"] = any(y == n.stated for _, y in eqs)
        row[side + "count"] = len(nums)
        row[side + "operation"] = n.tree[0] in ops
        row[side + "equation"] = "=" in ops
        row[side + "result"] = n.stated in nums
        row[side + "inputs"] = len(set(base) & set(nums))
        row[side + "full"] = not (Counter(base) - Counter(nums))
        row[side + "all"] = row[side + "full"] and n.stated in nums
        row[side + "last"] = bool(nums and nums[-1] == n.stated)
        for j, x in enumerate(base):
            row[side + "input" + str(j)] = x in nums
        if language != "numbers":
            fields = [
                ("names", terms, names),
                ("unique", distinct, names),
                ("upstream", prior, names),
            ]
            if language == "full":
                rel, args = bindings(n.line)
                other, nums_with_units = bindings(text)
                fields.extend(
                    [
                        ("phrases", pairs, bigrams),
                        ("chars", grams, tris),
                        ("relations", rel, other),
                        ("arguments", args, nums_with_units),
                    ]
                )
                row[side + "same_role"] = len(
                    {a for a, b in rel} & {a for a, b in other}
                )
                row[side + "same_object"] = len(
                    {b for a, b in rel} & {b for a, b in other}
                )
            for key, x, y in fields:
                row[side + key] = len(x & y)
                row[side + key + "sim"] = len(x & y) / len(x | y) if x or y else 0
    if language != "numbers":
        common = signature(prompt)[2] & signature(reply)[2]
        row["common"] = len(terms & common)
        row["specific"] = len(distinct & common)
        row["in_problem"] = len(distinct & common & signature(problem)[2])
        if language != "bag":
            obj = referents(lesson, k)
            q, a = content(prompt), content(reply)
            row["referent_question"] = len(obj & q)
            row["referent_reply"] = len(obj & a)
            row["shared_referent"] = len(obj & q & a & content(problem))
        if language == "full":
            # Compare how each candidate binds a number to a noun or a relation to its object.
            roles, args = bindings(n.line)
            for label, part in (("prompt", prompt), ("response", reply)):
                observed, nouns = bindings(part)
                row[label + "changed_argument"] = len(
                    {x for x, y in args - nouns} & {x for x, y in nouns - args}
                )
                row[label + "changed_scope"] = len(
                    {x for x, y in roles - observed} & {x for x, y in observed - roles}
                )
                row[label + "changed_relation"] = len(
                    {y for x, y in roles - observed} & {y for x, y in observed - roles}
                )
    return row


def examples(topic, language, draft=False):
    for i, c in enumerate(topic.cases):
        for t in rounds(c, draft):
            q, r = exchange(c, t)
            for k in ancestors(topic.lesson):
                yield (
                    (i, t, k),
                    signals(
                        topic.lesson, k, q, r, t, len(c.steps), language, topic.question
                    ),
                )


def delayed(row, d):
    return {
        **row,
        "delay": d,
        "left_at_response": row["remaining"] - d,
        "next": d == 1,
        "last": d == row["remaining"],
    }


def train_on(training, language, draft=False):
    rows, labels, later, future = [], [], [], []
    for topic in training:
        if topic.bank:
            raise ValueError("Question bank is evaluation-only")
        truth = {}
        for i, c in enumerate(topic.cases):
            stream = evidence_rows(c, topic.lesson, draft)
            for t, batch in zip(rounds(c, draft), stream, strict=True):
                q, r = exchange(c, t)
                truth[i, t] = set()
                for j, line in sentences(r).items():
                    truth[i, t].update(batch[j][0])
                    for k in ancestors(topic.lesson):
                        rows.append(
                            signals(
                                topic.lesson,
                                k,
                                q,
                                line,
                                t,
                                len(c.steps),
                                language,
                                topic.question,
                            )
                        )
                        labels.append([int(m in batch[j][0].get(k, ())) for m in MOVES])
        for (i, t, k), row in examples(topic, language, draft):
            for s in range(t + 1, len(topic.cases[i].steps) + 1):
                later.append(delayed(row, s - t))
                future.append(k in truth[i, s])

    def fit(x, y, multiple=False):
        base = LogisticRegression(solver="liblinear", random_state=0, max_iter=1000)
        return make_pipeline(
            DictVectorizer(), OneVsRestClassifier(base) if multiple else base
        ).fit(x, y)

    return fit(rows, labels, True), fit(later, future)


class Reader:
    """Act on released exchanges only. Batch inference across simultaneous recipients."""

    def __init__(self, lesson, model, language="full", current=False, keep_draft=False):
        self.lesson = lesson
        self.model, self.forecast = model
        self.language = language
        self.current = current
        self.keep_draft = keep_draft
        self.memory = defaultdict(dict)

    def update(self, view):
        if self.current:
            if self.keep_draft:
                for key, history in self.memory.items():
                    self.memory[key] = {s: p for s, p in history.items() if s[0] == 0}
            else:
                self.memory.clear()
        t = view["time"]
        keys, rows = zip(
            *(
                (
                    (i, k),
                    signals(
                        self.lesson,
                        k,
                        q,
                        r,
                        t,
                        view["ends"][i],
                        self.language,
                        view["problem"],
                    ),
                )
                for i, (q, r) in view["batch"].items()
                for k in ancestors(self.lesson)
            )
        )
        readings = {
            (i, k, j): signals(
                self.lesson,
                k,
                q,
                line,
                t,
                view["ends"][i],
                self.language,
                view["problem"],
            )
            for i, (q, r) in view["batch"].items()
            for j, line in sentences(r).items()
            for k in ancestors(self.lesson)
        }
        if readings:
            for (i, k, j), probs in zip(
                readings, self.model.predict_proba(list(readings.values()))
            ):
                for move, p in zip(MOVES, probs, strict=True):
                    self.memory[i, k][t, j, move] = float(p)

        future = {
            (i, k, s): delayed(row, s - t)
            for (i, k), row in zip(keys, rows)
            for s in range(t + 1, view["ends"][i] + 1)
        }
        self.later = {}
        if future:
            for key, p in zip(
                future, self.forecast.predict_proba(list(future.values()))[:, 1]
            ):
                self.later[key] = float(p)

    def offers(self, view):
        return {
            (i, k): dict(vals)
            for (i, k), vals in self.memory.items()
            if i in view["batch"]
        }, self.later

    def feedback(self, action, success):
        if action:
            for i, s in action.citations:
                if i not in success:
                    self.memory[i, action.step].pop(s, None)


def schedule(lesson, view, offers, order=None, after=-1, revisit=False):
    """Replan quantity discussions over original deadlines, accounting for reuse."""
    t = view["time"]
    ends = view["ends"]
    last = max(ends)
    ready = view["pages"]
    graph = neighbors(lesson)
    memory, later = offers
    options = {}
    bids = {}

    @lru_cache(None)
    def chance(i, k, u, v):
        if v > ends[i]:
            return 0.0
        miss = 1.0
        for when in range(max(u, t) + 1, v + 1):
            miss *= 1 - later[i, k, when]
        known = bids.get((i, k))
        return max(known[0] if known and known[1][0] > u else 0.0, 1.0 - miss)

    for k in graph:
        recipients = []
        for i in view["batch"]:
            old = []
            fresh = False
            for h in graph[k]:
                if (i, min(k, h), max(k, h)) in view["connected"]:
                    continue
                if (i, h) in ready:
                    old.append(ready[i, h])
                if (i, k) not in ready and ends[i] > t:
                    fresh = True
            rows = memory.get((i, k), {})
            # The same quotation can back more than one live dependency.
            scored = [
                (prob * sum(s[0] > u for u in old), prob, s)
                for s, prob in rows.items()
                if fresh or any(s[0] > u for u in old)
            ]
            if scored:
                _, prob, s = max(scored)
                bids[i, k] = (prob, s)
                recipients.append((i, s))
        if recipients:
            options[k] = Workshop(k, tuple(recipients))

    edges = dependencies(lesson)
    values = []
    for p, k in edges:
        table = {}
        for u in range(t - 1, last + 1):
            for v in range(t - 1, last + 1):
                if u == v:
                    continue
                early, late = sorted(((u, p), (v, k)))
                (x, a), (y, b) = early, late
                gain = 0.0
                for i in view["batch"]:
                    if (i, p, k) in view["connected"]:
                        continue
                    first, second = ready.get((i, a)), ready.get((i, b))
                    pa = (
                        chance(i, a, second, x)
                        if second is not None and x >= t
                        else 0.0
                    )
                    if first is not None:
                        pb = chance(i, b, first, y)
                    elif x >= t:
                        pb = chance(i, a, -1, x) * chance(i, b, x, y)
                    else:
                        pb = 0.0
                    gain += pa + (1.0 - pa) * pb
                if gain:
                    table[u, v] = gain
        values.append(table)
    return calendar_action(lesson, view, options, values, order, after, revisit)


def calendar_action(
    lesson,
    view,
    options,
    values,
    order=None,
    after=-1,
    revisit=False,
    single=None,
    introduced=None,
):
    """Choose the first action of a calendar using value tables for each edge."""
    t = view["time"]
    last = max(view["ends"])
    ready = view["pages"]
    rankings = {k: j for j, k in enumerate(order or ())}
    graph = neighbors(lesson)
    edges = dependencies(lesson)
    if introduced is None:
        introduced = {k for _, k in ready}
    best = (0.0, 0.0, 0)
    action = None
    slots = {k: t - 1 for k in graph}

    def solve(u, rank, first, used):
        nonlocal best, action
        gains = [
            table.get((slots[p], slots[k]), 0.0) for (p, k), table in zip(edges, values)
        ]
        additional = (
            sum(single.get((k, when), 0.0) for k, when in slots.items())
            if single
            else 0.0
        )
        score = (
            sum(gains) + additional,
            sum(g for g, (_, k) in zip(gains, edges) if k == lesson.final),
            -used,
        )
        if score > best:
            best, action = score, first
        for k, slot in slots.items():
            if slot >= t:
                continue
            nxt = rank if revisit and k in introduced else rankings.get(k, -1)
            if nxt < rank:
                continue
            for when in range(u, last + 1):
                if when == t and k not in options:
                    continue
                slots[k] = when
                solve(when + 1, nxt, options[k] if when == t else first, used + 1)
                slots[k] = t - 1

    solve(t, after, None, 0)
    return action
