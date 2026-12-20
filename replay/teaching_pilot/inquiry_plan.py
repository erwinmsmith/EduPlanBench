"""Forecast which quantity to discuss, then choose support for an observed assertion."""

import re
from collections import defaultdict
from functools import cache

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from .inquiry import ACTIVITIES, change, opportunities
from .linked_practice import ancestors
from .quantity_return import amounts, exchanges
from .reasoning_class import Workshop, dependencies, neighbors, sentences
from .reasoning_plan import (
    bindings,
    calendar_action,
    content,
    delayed,
    features_of,
    referents,
    signals,
)

REQUEST = re.compile(
    r"\b(?:how|what|which|where|why|who|find|calculate|determine|compute|work out|figure out|tell me|can you|could you)\b",
    re.IGNORECASE,
)
CONDITION = re.compile(
    r"\b(?:if|given that|knowing that|assuming|provided that|when)\b", re.IGNORECASE
)


@cache
def question_parts(prompt):
    """Separate the last requested quantity from conditions supplied before or after it."""
    request = list(REQUEST.finditer(prompt))
    if not request:
        return prompt, ""
    first = request[-1].start()
    end = prompt.find("?", first)
    rest = prompt[first : end + 1] if end >= 0 else prompt[first:]
    provided = prompt[:first]
    cond = CONDITION.search(rest)
    if cond:
        provided += " " + rest[cond.start() :]
        rest = rest[: cond.start()]
    return rest, provided


@cache
def roles(lesson, k, text):
    """Local comparisons across the reference, without topic or term IDs."""
    base = features_of(lesson, k)[0]
    ref = lesson.nodes[k].line
    result = lesson.nodes[k].stated
    ns = set(amounts(text))
    rel, args = bindings(ref)
    observed, pairs = bindings(text)
    names = content(text)
    own = referents(lesson, k)
    inputs = set().union(*(referents(lesson, h) for h in lesson.parents[k]))
    return {
        "given": len(ns & set(base)),
        "result": result in ns,
        "subject": len(own & names),
        "input_term": len(inputs & names),
        "role": len(rel & observed),
        "same_binding": len(args & pairs),
        "other_binding": len(
            {x for x, _ in args - pairs} & {x for x, _ in pairs - args}
        ),
        "shared_object": len(
            {y for _, y in rel - observed} & {y for _, y in observed - rel}
        ),
        "changed_condition": len(
            {x for x, _ in rel - observed} & {x for x, _ in observed - rel}
        ),
    }


def context(lesson, k, q):
    target, given = question_parts(q)
    return {
        part + name: v
        for part, text in [("request", target), ("condition", given)]
        for name, v in roles(lesson, k, text).items()
    }


def window(lesson, k, q, previous, t, end, mode, problem):
    _, oldr = previous
    row = signals(lesson, k, q, oldr, t, end, mode, problem)
    if mode == "full":
        row.update(context(lesson, k, q))
    return row


def resource(lesson, k, q, line, t, end, mode, problem):
    row = signals(lesson, k, q, line, t, end, mode, problem)
    if mode == "full":
        row.update(context(lesson, k, q))
        row.update({"claim_" + name: v for name, v in roles(lesson, k, line).items()})
    return row


def fit(training, mode):
    observed, resources, windows, targets = [], [], [], []
    now, arrivals = [], []
    for topic in training:
        if topic.bank:
            raise ValueError("Bank topic in training")
        lesson = topic.lesson
        steps = ancestors(lesson)
        for case in topic.cases:
            stream = exchanges(case.record, lesson)
            next(stream)
            rows = [
                {
                    idx: c.activity
                    for idx, c in opportunities(case, lesson, t, work, steps).items()
                }
                for t, work in enumerate(stream, 1)
            ]
            supported = [{k for _, k in row} for row in rows]
            replies = [
                {k for (_, k), m in row.items() if m != "locate"} for row in rows
            ]
            end = len(rows)
            previous = (topic.question, topic.draft)
            for t, (q, r) in enumerate(case.record.turns, 1):
                for k in steps:
                    base = window(lesson, k, q, previous, t, end, mode, topic.question)
                    now.append(base)
                    arrivals.append(
                        [int(k in supported[t - 1]), int(k in replies[t - 1])]
                    )
                    for d in range(1, end - t + 1):
                        windows.append(delayed(base, d))
                        targets.append(
                            [
                                int(k in supported[t - 1 + d]),
                                int(k in replies[t - 1 + d]),
                            ]
                        )
                    for j, line in sentences(r).items():
                        observed.append(
                            resource(lesson, k, q, line, t, end, mode, topic.question)
                        )
                        resources.append(
                            [int(m == rows[t - 1].get((j, k))) for m in ACTIVITIES]
                        )
                previous = (q, r)

    def train(x, y):
        base = LogisticRegression(solver="liblinear", random_state=0, max_iter=1000)
        return make_pipeline(DictVectorizer(), OneVsRestClassifier(base)).fit(x, y)

    return train(observed, resources), train(now, arrivals), train(windows, targets)


def transition(lesson, a, b, t, until, end):
    return {
        "forward": a < b,
        "gap": until - t,
        "left": end - t,
        "remaining": end - until,
        "start": a,
        "finish": b,
        "source_count": len(lesson.parents[a]),
        "target_count": len(lesson.parents[b]),
        "source_goal": a == lesson.final,
        "target_goal": b == lesson.final,
        "ends": until == end,
        "adjacent": until == t + 1,
        "forward_end": a < b and until == end,
        "forward_gap": (until - t) if a < b else 0,
    }


def fit_followup(training):
    rows, labels, checks, outcomes = [], [], [], []
    for topic in training:
        if topic.bank:
            raise ValueError("Bank in training")
        lesson = topic.lesson
        graph = neighbors(lesson)
        for case in topic.cases:
            stream = exchanges(case.record, lesson)
            next(stream)
            evidence = [
                opportunities(case, lesson, t, row, tuple(graph))
                for t, row in enumerate(stream, 1)
            ]
            returns = [
                {k for (j, k), c in row.items() if c.entry is not None}
                for row in evidence
            ]
            for t, opened in enumerate(evidence, 1):
                for (j, k), item in opened.items():
                    if t < len(evidence):
                        checks.append(revision_signals(lesson, k, t, len(evidence)))
                        outcomes.append(
                            any(
                                change(item, new)
                                for batch in evidence[t:]
                                for (s, h), new in batch.items()
                                if k == h
                            )
                        )
                for a in sorted({k for j, k in opened}):
                    for b in graph[a]:
                        for until in range(t + 1, len(evidence) + 1):
                            rows.append(
                                transition(lesson, a, b, t, until, len(evidence))
                            )
                            labels.append(any(b in r for r in returns[t:until]))

    def reg(x, y):
        return make_pipeline(
            DictVectorizer(),
            LogisticRegression(solver="liblinear", random_state=0, max_iter=1000),
        ).fit(x, y)

    return reg(rows, labels), reg(checks, outcomes)


def revision_signals(lesson, k, t, end):
    return {
        "position": k,
        "time": t,
        "left": end - t,
        "end": end,
        "goal": k == lesson.final,
        "inputs": len(lesson.parents[k]),
    }


def revision_chances(model, lesson, ends):
    rows = {
        (k, t, n): revision_signals(lesson, k, t, n)
        for k in ancestors(lesson)
        for n in sorted(set(ends))
        for t in range(1, n)
    }
    if not rows:
        return {}
    return dict(
        zip(
            rows,
            map(float, model.predict_proba(list(rows.values()))[:, 1]),
            strict=True,
        )
    )


def followup(model, lesson, ends):
    rows = {
        (a, b, t, u, n): transition(lesson, a, b, t, u, n)
        for a, targets in neighbors(lesson).items()
        for b in targets
        for n in sorted(set(ends))
        for t in range(1, n)
        for u in range(t + 1, n + 1)
    }
    if not rows:
        return {}
    return {
        key: float(p)
        for key, p in zip(
            rows, model.predict_proba(list(rows.values()))[:, 1], strict=True
        )
    }


class Planner:
    def __init__(self, lesson, models, mode="full", policy="adaptive"):
        self.lesson = lesson
        self.steps = ancestors(lesson)
        self.model, self.immediate, self.forecast, self.conditional = models
        self.table = None
        self.mode = mode
        self.policy = policy
        self.previous = {}
        self.memory = defaultdict(dict)
        self.introduced = set()
        self.last = -1
        self.graph = neighbors(lesson)

    def choose(self, view):
        t = view["time"]
        rows = {}
        now = {}
        for i, (q, r) in view["batch"].items():
            if r:
                raise ValueError("Do not expose the upcoming answer")
            previous = self.previous.get(i, (view["problem"], view["draft"]))
            for k in self.steps:
                base = window(
                    self.lesson,
                    k,
                    q,
                    previous,
                    t,
                    view["ends"][i],
                    self.mode,
                    view["problem"],
                )
                now[i, k, t] = base
                for d in range(1, view["ends"][i] - t + 1):
                    rows[i, k, t + d] = delayed(base, d)
        forecast = {}
        for group, model in ((now, self.immediate), (rows, self.forecast)):
            if group:
                for key, (p, r) in zip(
                    group, model.predict_proba(list(group.values())), strict=True
                ):
                    forecast[key] = (float(p), min(float(p), float(r)))
        order = None
        if self.policy in ("ordered", "revisit", "rolling") or (
            self.policy == "prepared" and self.introduced
        ):
            order = self.steps
        if self.policy == "reverse":
            order = self.steps[::-1]
        memory = {} if self.policy == "current" else self.memory
        if self.table is None:
            self.table = followup(self.conditional[0], self.lesson, view["ends"])
            self.revision = revision_chances(
                self.conditional[1], self.lesson, view["ends"]
            )
        single = defaultdict(float)
        for (i, k, u), (chance, _) in forecast.items():
            if (i, k) not in view["pages"] and u < view["ends"][i]:
                single[k, u] += chance * self.revision[k, u, view["ends"][i]]
        values = calendar_values(self.lesson, view, forecast, memory, self.table)
        return calendar_action(
            self.lesson,
            view,
            {k: k for k in self.steps},
            values,
            order,
            self.last,
            self.policy in ("revisit", "prepared"),
            single,
            self.introduced,
        )

    def respond(self, view, k, batch):
        t = view["time"]
        if self.policy == "current":
            self.memory.clear()
        rows = {
            (i, h, j): resource(
                self.lesson, h, q, line, t, view["ends"][i], self.mode, view["problem"]
            )
            for i, (q, r) in batch.items()
            for j, line in sentences(r).items()
            for h in self.steps
        }
        self.previous = dict(batch)
        if rows:
            for (i, h, j), probs in zip(
                rows, self.model.predict_proba(list(rows.values())), strict=True
            ):
                for m, p in zip(ACTIVITIES, probs, strict=True):
                    self.memory[i, h][t, j, m] = float(p)
        if k is None:
            return None
        offers = []
        for i in batch:
            parents = [
                view["pages"][i, h]
                for h in self.graph[k]
                if (i, h) in view["pages"]
                and (i, min(k, h), max(k, h)) not in view["connected"]
            ]
            vals = self.memory[i, k]
            candidates = []
            for s, p in vals.items():
                ready = sum(s[0] > u for u in parents) if s[2] != "locate" else 0
                if s[0] == t or ready:
                    candidates.append((p * ready, p, s))
            if candidates:
                offers.append((i, max(candidates)[2]))
        return Workshop(k, tuple(offers))

    def feedback(self, action, success):
        if not action:
            return
        if success:
            if self.policy in ("ordered", "reverse") or (
                action.step not in self.introduced
                and (
                    self.policy == "revisit"
                    or (self.policy == "prepared" and self.introduced)
                )
            ):
                order = self.steps[::-1] if self.policy == "reverse" else self.steps
                self.last = max(self.last, order.index(action.step))
            self.introduced.add(action.step)
        for i, s in action.citations:
            if i not in success:
                self.memory[i, action.step].pop(s, None)


def calendar_values(lesson, view, forecast, memory, conditional):
    """Estimate the return window conditional on a new opening, or use known work."""
    t = view["time"]
    ends = view["ends"]
    values = []

    def return_prob(i, k, opened, until):
        if until > ends[i] or until <= opened:
            return 0.0
        known = max(
            (
                p
                for (s, j, m), p in memory.get((i, k), {}).items()
                if s > opened and m != "locate"
            ),
            default=0.0,
        )
        prob = 1.0
        for s in range(max(t, opened + 1), until + 1):
            prob *= 1 - forecast[i, k, s][1]
        return max(known, 1 - prob)

    for p, k in dependencies(lesson):
        table = {}
        for u in range(t - 1, max(ends) + 1):
            for v in range(t - 1, max(ends) + 1):
                if u == v:
                    continue
                (x, a), (y, b) = sorted(((u, p), (v, k)))
                gain = 0.0
                for i in view["batch"]:
                    if (i, p, k) in view["connected"]:
                        continue
                    first = view["pages"].get((i, a))
                    second = view["pages"].get((i, b))
                    early = (
                        return_prob(i, a, second, x)
                        if second is not None and x >= t
                        else 0.0
                    )
                    if first is not None:
                        late = return_prob(i, b, first, y)
                    elif t <= x < y <= ends[i]:
                        late = forecast[i, a, x][0] * conditional[a, b, x, y, ends[i]]
                    else:
                        late = 0.0
                    gain += early + (1 - early) * late
                if gain:
                    table[u, v] = gain
        values.append(table)
    return values
