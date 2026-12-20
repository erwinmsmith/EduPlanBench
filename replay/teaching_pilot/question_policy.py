"""Forecast what a case can contribute before asking the next question."""

import re
from functools import cache, lru_cache
from itertools import pairwise

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .active_questions import Ask, FollowUp, Prepare, revise
from .calculations import Slot, leaves
from .linked_practice import ancestors
from .quantity_return import amounts, question_step, read, words
from .quantity_return import terms as distinct


@lru_cache
def context(lesson, k):
    row = lesson.nodes[k]
    base = tuple(
        lesson.nodes[x.index].stated if isinstance(x, Slot) else x
        for x in leaves(row.tree)
    )
    upstream = set().union(*(words(lesson.nodes[p].line) for p in lesson.parents[k]))
    return base, words(row.line), upstream


def signals(lesson, k, prompt, earlier, left, mode, reply=None):
    """Only visible exchanges, the worked reference and the public timetable."""
    base, terms, prior = context(lesson, k)
    if mode == "current":
        earlier = earlier[-1:]
    amount = lesson.nodes[k].stated
    parents = {lesson.nodes[p].stated for p in lesson.parents[k]}
    row = {
        f"left={left}": 1,
        f"position={len(earlier)}": 1,
        f"depth={k}": 1,
        f"final={k == lesson.final}": 1,
        f"arity={len(base)}": 1,
        f"branches={len(parents)}": 1,
    }

    def add(prefix, text):
        nums = amounts(text)
        row[f"{prefix}:count={len(nums)}"] = 1
        if set(base).issubset(nums):
            row[prefix + ":all_inputs"] = 1
        if set(base) & set(nums):
            row[prefix + ":any_input"] = 1
        if set(base) & set(nums) and amount not in nums:
            row[prefix + ":inputs_only"] = 1
        for j, x in enumerate(nums):
            row[f"{prefix}:n={x}"] = 1
            row[f"{prefix}:ordinal={j}/{x}"] = 1
            if x == amount:
                row[prefix + ":target"] = 1
            if x in parents:
                row[prefix + ":parent"] = 1
            if x in base:
                row[f"{prefix}:input={base.index(x)}"] = 1
        if mode == "numbers":
            return
        tokens = re.findall(r"[a-z]+|[?=+*/-]", text.casefold())
        if prefix == "ask":
            for w in tokens:
                row["word=" + w] = 1
            for a, b in pairwise(tokens):
                row["pair=" + a + "_" + b] = 1
            focus = question_step(lesson, text, {})
            if focus is not None:
                row["request=" + str(focus == k)] = 1
        if "?" in tokens:
            row[prefix + ":question"] = 1
        if "=" in tokens:
            row[prefix + ":equation"] = 1
        if lesson.nodes[k].tree[0] in tokens:
            row[prefix + ":operation"] = 1
        vs = words(text)
        if vs & distinct(lesson)[k]:
            row[prefix + ":unique_name"] = 1
        if vs & terms:
            row[prefix + ":names_target"] = 1
        if vs & prior:
            row[prefix + ":names_input"] = 1

    add("ask", prompt)
    if reply is not None:
        add("response", reply)
        if mode != "numbers":
            for token in re.findall(r"[a-z]+|[?=+*/-]", reply.casefold()):
                row["response_word=" + token] = 1
    if earlier:
        add("last", earlier[-1][1])
        if mode != "current":
            for q, r in earlier:
                add("previous_ask", q)
                add("previous_reply", r)
    return row


def samples(training, mode, *, after=False):
    for topic in training:
        if topic.bank:
            raise ValueError("An evaluation question entered training")
        # Only the recorded exchange supplies the target.
        for c in topic.cases:
            for r, event in enumerate(c.steps):
                prompt = c.record.turns[r][0]
                for k in ancestors(topic.lesson):
                    if k in c.initial:
                        continue
                    if k in event.prompts:
                        tag = "complete" if k in event.worked else "open"
                    elif k in event.worked:
                        tag = "show"
                    elif k in event.exposed:
                        tag = "disclose"
                    else:
                        tag = "other"
                    yield (
                        signals(
                            topic.lesson,
                            k,
                            prompt,
                            c.record.turns[:r],
                            len(c.steps) - r,
                            mode,
                            c.record.turns[r][1] if after else None,
                        ),
                        ("usable" if k in event.prompts else "other") if after else tag,
                    )


class Forecast:
    """Learn prompt function and subsequent calculation jointly on other questions."""

    def __init__(self, mode, training):
        self.mode = mode
        x, y = zip(*samples(training, mode), strict=True)
        self.model = make_pipeline(
            DictVectorizer(), LogisticRegression(solver="lbfgs", max_iter=1000)
        )
        self.model.fit(x, y)
        self.rows = len(y)
        past, labels = zip(*samples(training, mode, after=True), strict=True)
        self.reader = make_pipeline(
            DictVectorizer(), LogisticRegression(solver="liblinear", max_iter=1000)
        )
        self.reader.fit(past, labels)

    def review(self, batch):
        return self.reader.predict_proba(batch)[
            :, list(self.reader.classes_).index("usable")
        ]

    def predict(self, batch):
        v = self.model.predict_proba(batch)
        return {name: v[:, i] for i, name in enumerate(self.model.classes_)}


@cache
def continuation(offers, known, remaining):
    """Best sequence of distinct prepared exercises from the current archive.
    Each archive release supplies a worked step even when its hint is unsuitable.
    The objective is lexicographic in linked and total usable exercises.
    """
    if not remaining or not offers:
        return (0.0, 0.0)
    plans = []
    for index, (k, parents, prob, linked) in enumerate(offers):
        ready = linked or bool(known.intersection(parents))
        rest = offers[:index] + offers[index + 1 :]
        a, b = continuation(rest, known | {k}, remaining - 1)
        plans.append((a + prob * ready, b + prob))
    return max(plans)


class Planner:
    """Plan against the public display, live questions and private past work."""

    def __init__(self, lesson, model, strategy):
        self.lesson = lesson
        self.steps = ancestors(lesson)
        self.model = model
        self.strategy = strategy
        self.seen = {}
        self.examples = {}
        self.hints = {}
        self.view = None
        self.entries = {}
        self.claims = {}
        self.draft = {}
        self.draft_entries = {}

    def _read(self, history, claims, t, q, reply):
        numeric = self.model.mode == "numbers"
        row = tuple(
            read(
                self.lesson,
                self.view["question"],
                t,
                q,
                reply,
                history,
                numeric=numeric,
            )
        )
        revise(claims, self.lesson, reply, row, numeric=numeric)

    def _follow(self, i, k, *, archived=False):
        claims = self.claims.get(i, self.draft)
        if archived and self.model.mode == "current":
            claims = self.draft
        candidates = [claims[p] for p in self.lesson.parents[k] if p in claims]
        if not candidates:
            return None
        # Repair a mistake before asking for justification or routine reuse.
        prior = max(
            candidates,
            key=lambda e: (
                e.calc.stated != self.lesson.nodes[e.step].stated,
                e.kind != "reuse",
                e.at,
            ),
        )
        history = self.entries.get(i, self.draft_entries)
        if archived and self.model.mode == "current":
            history = self.draft_entries
        other = next(
            (
                str(e.calc.stated)
                for e in reversed(history.values())
                if e.step == prior.step
                and e.at[0] < prior.at[0]
                and e.calc.stated != self.lesson.nodes[e.step].stated
            ),
            None,
        )
        return FollowUp.for_entry(prior, other)

    def update(self, batch):
        if self.model.mode == "current":
            self.examples = {}
            self.hints = {}
        for ref in batch["new_examples"]:
            self.examples[ref.step] = ref
        cues = []
        origins = []
        for i, (q, r) in batch["exchanges"].items():
            trace = self.seen.setdefault(i, [])
            for k in self.steps:
                cues.append(
                    signals(
                        self.lesson,
                        k,
                        q,
                        trace,
                        self.view["offers"][i]["left"],
                        self.model.mode,
                        r,
                    )
                )
                origins.append(
                    (k, i, self.view["round"], self._follow(i, k, archived=True))
                )
            if self.model.mode == "current":
                self.seen[i] = [(q, r)]
                self.entries[i] = dict(self.draft_entries)
                self.claims[i] = dict(self.draft)
            else:
                trace.append((q, r))
            self._read(
                self.entries.setdefault(i, dict(self.draft_entries)),
                self.claims.setdefault(i, dict(self.draft)),
                self.view["round"],
                q,
                r,
            )
        for value, (k, i, t, follow) in zip(
            self.model.review(cues), origins, strict=True
        ):
            if k not in self.hints or value > self.hints[k][0]:
                self.hints[k] = (float(value), i, t, follow)

    def choose(self, view):
        continuation.cache_clear()
        self.view = view
        if view["round"] == 1:
            self._read(self.draft_entries, self.draft, 0, "", view["draft"])
        cases = list(view["offers"])
        queries = [
            signals(
                self.lesson,
                k,
                view["offers"][i]["prompt"],
                self.seen.get(i, ()),
                view["offers"][i]["left"],
                self.model.mode,
            )
            for i in cases
            for k in self.steps
        ]
        v = {
            name: x.reshape(len(cases), -1)
            for name, x in self.model.predict(queries).items()
        }
        earned = frozenset(view["worked"])
        asked = set(view["open"])
        closed = set(view["shown"])
        archive = []
        options = []
        for k, ref in self.examples.items():
            if k in earned:
                continue
            if k in asked:
                probability, action, connected = 1.0, ref, k in view["linked"]
            elif k not in closed:
                probability, i, t, follow = self.hints[k]
                action = Prepare(i, t, ref, follow)
                connected = bool(follow or earned.intersection(self.lesson.parents[k]))
            else:
                continue
            # A later example cannot create a prior link retroactively.
            parents = () if k in asked else self.lesson.parents[k]
            archive.append((k, parents, probability, connected))
            options.append((k, action, probability, connected, 1.0))
        # Score the most likely intended step for every upcoming interview.
        for i, case in enumerate(cases):
            batch = []
            for j, k in enumerate(self.steps):
                if k in earned or (k in closed and k not in asked):
                    continue
                chance = float(v["complete"][i, j])
                worked = chance + float(v["show"][i, j])
                follow = self._follow(case, k)
                if k in asked:
                    chance = worked
                    connected = k in view["linked"]
                else:
                    connected = bool(
                        follow or earned.intersection(self.lesson.parents[k])
                    )
                batch.append((k, Ask(case, k, follow), chance, connected, worked))
            if batch:
                options.append(max(batch, key=lambda x: x[2]))
        if not options:
            return None

        def rank(option):
            k, action, q, linked, worked = option
            if self.strategy == "ordered":
                return -k, q
            if self.strategy == "immediate":
                return q, linked
            if self.strategy == "linked":
                return linked, q
            # Replan after each actual response. An interview that supplies the
            # target unlocks its uses. Without a solution it remains available.
            remaining = view["remaining"] - 1
            others = tuple(o for o in archive if o[0] != k)
            after = continuation(others, earned | {k}, remaining)
            before = (
                continuation(tuple(archive), earned, remaining)
                if isinstance(action, Ask)
                else (0.0, 0.0)
            )
            return (
                linked * q + worked * after[0] + (1 - worked) * before[0],
                q + worked * after[1] + (1 - worked) * before[1],
                q,
            )

        return max(options, key=rank)[1]
