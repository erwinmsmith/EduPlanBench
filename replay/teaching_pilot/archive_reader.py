"""Question-disjoint observation and review policies for the tutoring archive."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .case_file import goals
from .evidence_filter import signals
from .fading import opening
from .followup_text import digits, number
from .worksheet import derive


@dataclass
class Reader:
    vector: DictVectorizer
    model: LogisticRegression

    @classmethod
    def fit(cls, rows):
        attributes, labels, weights = zip(*rows, strict=True)
        v = DictVectorizer()
        x = v.fit_transform(attributes)
        return cls(
            v, LogisticRegression(max_iter=1000).fit(x, labels, sample_weight=weights)
        )

    def probability(self, rows):
        return self.model.predict_proba(self.vector.transform(rows))[:, 1]

    def predict(self, rows):
        return self.model.predict(self.vector.transform(rows))


@dataclass
class File:
    problem: int
    session: int
    case: dict
    turns: tuple
    semantics: bool

    @cached_property
    def agenda(self):
        return goals(self.case)

    @cached_property
    def inputs(self):
        return [
            [signals(self.case, pair, k, self.semantics) for pair in self.turns]
            for k in self.agenda
        ]

    @property
    def end(self):
        return len(self.turns) - 1

    def sample(self, i, t, open_reply):
        x = self.inputs[i][t]
        if not open_reply:
            return {k: v for k, v in x.items() if not k.startswith("reply_")}
        return x

    def attributes(self, i, opened, show_teachers):
        """Only observed replies contribute learner features. The index
        can expose the remaining instructor prompts, never their annotations.
        """
        k = self.agenda[i]
        state = {
            "opening": opening(self.case)[k],
            "n": len(self.turns),
            "read": len(opened),
        }
        timeline = range(len(self.turns)) if show_teachers else sorted(opened)
        flags = {}
        for t in timeline:
            v = self.sample(i, t, t in opened)
            for key, x in v.items():
                if not isinstance(x, (bool, np.bool_)):
                    state[key] = x
                    continue
                if t == self.end:
                    state["last_" + key] = bool(x)
                if x:
                    flags.setdefault(key, []).append(t)
        for key, dates in flags.items():
            state[key] = True
            state["count_" + key] = len(dates)
        # Compare order, including ties where the instructor goes first.
        for key in (
            "focus",
            "target",
            "input_focus",
            "relation",
            "relation_value",
            "statement",
            "explicit",
        ):
            a = flags.get("ask_" + key, [])
            b = flags.get("reply_" + key, [])
            if a and b:
                state["teacher_first_" + key] = a[0] <= b[0]
        for first in (
            "ask_focus",
            "ask_relation",
            "ask_inputs",
            "ask_relation_value",
            "reply_old",
        ):
            for second in ("reply_focus", "reply_input_focus", "reply_relation_value"):
                if first in flags and second in flags:
                    state[first + "_before_" + second] = (
                        flags[first][0] <= flags[second][0]
                    )
                    state[first + "_after_" + second] = (
                        flags[first][-1] > flags[second][-1]
                    )
        return state


def fit(files, labels, anchors, held_out):
    """A file contributes total weight one per step, split over read budgets.
    Fit on complete files and all suffixes, without the held-out problem.
    """
    plans = []
    recent = []
    visible = []
    hidden = []
    for n, f in enumerate(files):
        if f.problem == held_out:
            continue
        weight = 1 / len(f.turns)
        for i, k in enumerate(f.agenda):
            recent.append((f.attributes(i, {f.end}, False), labels[n][k][0], 1.0))
            for t in range(len(f.turns)):
                y = int(k in anchors[f.problem, f.session][t])
                visible.append((f.sample(i, t, True), y, 1.0))
                hidden.append((f.sample(i, t, False), y, 1.0))
                plans.append(
                    (
                        f.attributes(i, set(range(t, f.end + 1)), True),
                        labels[n][k][0],
                        weight,
                    )
                )
    return (
        Reader.fit(plans),
        Reader.fit(visible),
        Reader.fit(hidden),
        Reader.fit(recent),
    )


def proof_scores(f, visible, hidden):
    def read(model, opened):
        x = [
            f.sample(i, t, opened)
            for i in range(len(f.agenda))
            for t in range(f.end + 1)
        ]
        return model.probability(x).reshape(len(f.agenda), -1)

    return read(visible, True), read(hidden, False)


def choose(probs, opened):
    """Expected number of steps with a first useful explanation. Conditional
    independence is a search heuristic. The grader uses actual explanations.
    """
    pending = [t for t in range(probs.shape[1]) if t not in opened]
    if not pending:
        raise ValueError("Archive exhausted")
    missing = (1 - probs[:, sorted(opened)]).prod(axis=1)
    return max(pending, key=lambda t: (missing @ probs[:, t], t))


def orders(f, scores):
    """Only revealed columns may replace prompt-only predictions."""
    visible, hidden = scores
    for name in ("newest", "fixed", "adaptive"):
        estimates = hidden.copy()
        estimates[:, f.end] = visible[:, f.end]
        opened = {f.end}
        seq = []
        while len(opened) < len(f.turns):
            date = (
                f.end - len(opened) if name == "newest" else choose(estimates, opened)
            )
            seq.append(date)
            opened.add(date)
            if name == "adaptive":
                estimates[:, date] = visible[:, date]
        yield name, tuple(seq)


def suggest(f, model, scores, sequences, show_teachers=True):
    visible, hidden = scores
    queries = []
    lookup = []
    for selected in sequences:
        for i, k in enumerate(f.agenda):
            queries.append(f.attributes(i, selected, show_teachers))
            likelihood = hidden[i].copy() if show_teachers else np.full(f.end + 1, -1.0)
            for t in selected:
                likelihood[t] = visible[i, t]
            lookup.append((k, int(likelihood.argmax())))
    choices = model.predict(queries)
    batch = len(f.agenda)
    result = []
    for offset in range(0, len(choices), batch):
        result.append(
            {
                k: (str(activity), t if activity in ("reuse", "contrast") else -1)
                for (k, t), activity in zip(
                    lookup[offset : offset + batch],
                    choices[offset : offset + batch],
                    strict=True,
                )
            }
        )
    return result


def match(case, turns):
    """Literal first occurrence baseline with value roles inferred solely by equality."""
    result = {}
    values = list(derive(case["steps"]).values())
    for k in goals(case):
        target = number(values[k])
        replies = [i for i, (_, y) in enumerate(turns) if target in digits(y)]
        prompts = [i for i, (q, _) in enumerate(turns) if target in digits(q)]
        if not replies:
            result[k] = (opening(case)[k].replace("explain", "justify"), -1)
        elif prompts and prompts[0] <= replies[0]:
            result[k] = ("transfer", -1)
        else:
            result[k] = ("reuse", replies[0])
    return result


def factors(f, k, proposal, reading):
    """Check what the teacher supplied through the first use of the answer,
    its context there and at the last mention, and any subsequent revisions.
    """
    i = f.agenda.index(k)
    activity, t = proposal
    key = number(list(derive(f.case["steps"]).values())[k])
    obs = [t for t, (_, y) in enumerate(f.turns) if key in digits(y)]
    first = obs[0] if obs else f.end
    last = obs[-1] if obs else f.end
    feats = {"match": activity, "said": bool(obs), "repeat": len(obs) > 1}
    if reading:
        feats["model"] = reading[0]
        feats["same"] = reading[1] == t
    for part, scope in (
        ("before", range(first + 1)),
        ("first", [first]),
        ("last", [last]),
        ("after", range(last + 1, f.end + 1)),
    ):
        for pos in scope:
            for word, v in f.inputs[i][pos].items():
                if (
                    word.startswith(("ask_", "reply_"))
                    and (part != "before" or word.startswith("ask_"))
                    and v
                ):
                    feats[part + "_" + word] = True
    return feats


def verify(files, labels, readings, mode):
    """No labels from the held-out problem enter the verifier. Use the
    nominated example, then the first matching reply, then the latest reply.
    """
    rows = []
    plans = [{} for f in files]
    for n, f in enumerate(files):
        guess = match(f.case, f.turns)
        for k in f.agenda:
            h = readings[f.problem, f.session, k, mode] if readings else None
            x = factors(f, k, guess[k], h)
            t = next(
                (s for s in (h[1] if h else -1, guess[k][1], f.end) if 0 <= s <= f.end),
                f.end,
            )
            rows.append((f.problem, n, k, t, x))
    for held in sorted({f.problem for f in files}):
        model = Reader.fit(
            [(x, labels[n][k][0], 1.0) for j, n, k, t, x in rows if j != held]
        )
        subset = [r for r in rows if r[0] == held]
        decisions = model.predict([x for j, n, k, t, x in subset])
        for (_, n, k, t, _), a in zip(subset, decisions, strict=True):
            plans[n][k] = (str(a), t if a in ("reuse", "contrast") else -1)
    return plans
