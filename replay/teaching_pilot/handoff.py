"""Allocate logged MathDial tutoring turns, then assign a follow-up to each finished case."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from construct_audit.dialogue import BUDGETS, save
from eduplan_v3.build import native_case

from .branch_tutor import read_turns, state_graph
from .joint_kt import paired
from .revision_tutor import annotations, landmarks

ACTIONS = {
    "Yes": "independent",
    "Yes, but I had to reveal the answer": "transfer",
    "No": "repair",
}
MODES = ("time", "teacher", "numbers", "latest", "full")


@dataclass(frozen=True)
class Session:
    key: str
    question: str
    draft: str
    target: str
    turns: tuple
    label: str


def read(bank, source):
    keys = [json.loads(x)["unit"] for x in bank.read_text().splitlines()]
    reserved = set(keys)
    if len(reserved) != len(keys):
        raise ValueError("Duplicate bank problem")
    train = []
    test = defaultdict(list)
    excluded = Counter()
    with gzip.open(source) as f:
        for raw in map(json.loads, f):
            data = native_case(raw)
            if not data:
                excluded["outside_native"] += 1
                continue
            key, q, ref = data
            turns = read_turns(ref["dialogue"])
            label = ACTIONS.get(raw["metadata"].get("self-correctness"))
            if not turns or not label:
                excluded["bank" if key in reserved else "train"] += 1
                continue
            s = Session(
                key,
                q["question"],
                q["student_work"],
                raw["correct_answer"].split()[-1],
                turns,
                label,
            )
            (test[key] if key in reserved else train).append(s)
    if set(test) != reserved or any(s.key in reserved for s in train):
        raise ValueError("Partition mismatch")
    lessons = [test[k] for k in keys]
    for group in lessons:
        if len({(s.question, s.draft, s.target) for s in group}) != 1:
            raise ValueError("Different initial work")
    return train, lessons, excluded


class Seminar:
    """One opening exchange per case. A further turn advances just the selected case.
    Never expose original order, hidden length, outcome, future menu or a live grade.
    """

    def __init__(self, sessions):
        if not sessions or any(not s.turns for s in sessions):
            raise ValueError("Missing session")
        if len({(s.question, s.draft, s.target) for s in sessions}) != 1:
            raise ValueError("Different problem")
        self._sessions = tuple(sessions)
        self.depth = [1] * len(sessions)
        self.clock = len(sessions)
        self.routes = {}
        self._done = []

    def observe(self):
        first = self._sessions[0]
        pending = tuple(
            i
            for i, s in enumerate(self._sessions)
            if self.depth[i] == len(s.turns) and i not in self.routes
        )
        history = {
            i: s.turns[: self.depth[i]]
            for i, s in enumerate(self._sessions)
            if i not in self.routes
        }
        return (first.question, first.draft, first.target), history, pending

    def advance(self, i):
        _, history, pending = self.observe()
        if pending or i not in history:
            raise ValueError("Route finished work first, then select an open case")
        self.depth[i] += 1
        self.clock += 1
        return self._sessions[i].turns[self.depth[i] - 1]

    def assign(self, i, move):
        if i not in self.observe()[2] or move not in ACTIONS.values():
            raise ValueError("Invalid follow-up")
        self.routes[i] = move
        self._done.append((self.clock, i))

    def score(self, cutoff):
        if self.observe()[1]:
            raise RuntimeError("No online grades")
        return tuple(
            (i, self.routes[i] == self._sessions[i].label)
            for tick, i in self._done
            if tick <= cutoff
        )


def mentions(text, target):
    return bool(
        re.search(
            r"(?<![\d.])" + re.escape(target.replace(",", "")) + r"(?!\d|\.\d)",
            text.replace(",", ""),
        )
    )


def features(s, n):
    """Inputs strictly through n. The target number is supplied to every tutor."""
    if not 1 <= n <= len(s.turns):
        raise ValueError("Invalid prefix")
    q, r = zip(*s.turns[:n], strict=True)
    teacher = {
        "teacher_now": mentions(q[-1], s.target),
        "teacher_ever": any(mentions(x, s.target) for x in q),
    }
    latest = {"learner_now": mentions(r[-1], s.target)}
    memory = {"learner_past": any(mentions(x, s.target) for x in r[:-1])}
    return (
        {"turn": str(n), "bias": True},
        teacher,
        latest,
        memory,
        s.question,
        s.draft,
        " ".join(q),
        q[-1],
        r[-1],
        " ".join(r[:-1]),
    )


COLUMNS = {
    "time": [0],
    "teacher": [0, 1, 4, 5, 6, 7],
    "numbers": [0, 1, 2, 3, 4, 5, 6, 7],
    "latest": [0, 1, 2, 4, 5, 6, 7, 8],
    "full": list(range(10)),
}


def estimate(train, lessons):
    """Fit on non-bank problems only. Precompute causal prefix outputs for simulation."""
    tv = [s for group in lessons for s in group]
    examples = [(s, n) for s in train + tv for n in range(1, len(s.turns) + 1)]
    n = sum(len(s.turns) for s in train)
    rows = [features(s, t) for s, t in examples]
    cols = []
    for j, x in enumerate(zip(*rows, strict=True)):
        v = DictVectorizer() if j < 4 else TfidfVectorizer()
        cols.append(v.fit(x[:n]).transform(x))
    last = np.array([t == len(s.turns) for s, t in examples])
    targets = np.array([s.label for s in train])
    remaining = np.array([len(s.turns) - t for s, t in examples[:n]])
    estimates = {}
    for mode, indices in COLUMNS.items():
        x = hstack([cols[j] for j in indices], format="csr")
        route = LogisticRegression(max_iter=1000).fit(x[:n][last[:n]], targets)
        length = Ridge(solver="lsqr", fit_intercept=False).fit(
            x[:n][~last[:n]], remaining[~last[:n]]
        )
        eta = length.predict(x[n:])
        if not np.isfinite(eta).all():
            raise ArithmeticError("Invalid duration estimate")
        actions = route.predict(x[n:][last[n:]])
        estimates[mode] = (
            {(id(s), k): v for (s, k), v in zip(examples[n:], eta, strict=True)},
            dict(zip(map(id, tv), actions, strict=True)),
        )
    return estimates


def play(group, mode, estimates):
    env = Seminar(group)
    if mode not in (*MODES, "serial", "round", "once"):
        raise ValueError("Unknown controller")
    depth = env.depth
    eta, decisions = estimates[mode if mode in MODES else "full"]
    initial = tuple(eta[id(s), 1] for s in group)
    at = 0
    changes = 0
    while True:
        _, open_cases, pending = env.observe()
        if not open_cases:
            break
        if pending:
            for j in pending:
                env.assign(j, decisions[id(group[j])])
            continue
        if mode == "round":
            k = min(open_cases, key=lambda i: (depth[i], i))
        elif mode == "serial":
            k = min(open_cases)
        elif mode == "once":
            k = min(open_cases, key=initial.__getitem__)
        else:
            k = min(open_cases, key=lambda i: eta[id(group[i]), depth[i]])
        changes += int(at != k and at in open_cases and depth[at] > 1)
        env.advance(k)
        at = k
    return env, changes


def audit(lessons):
    results = []
    for j, ((case, spec), sessions) in enumerate(zip(annotations(), lessons)):
        if not sessions[0].key.startswith(case["unit"]):
            raise ValueError("Problem mismatch")
        state_graph([s.turns for s in sessions], case, spec)
        goals = dict(landmarks(case, spec))
        for i, s in enumerate(sessions):
            last = goals[i, len(s.turns) - 1]
            label = (
                "independent"
                if ("close", "") in last
                else "transfer"
                if ("transfer", "") in last
                else "repair"
            )
            results.append(
                {
                    "problem": j,
                    "session": i,
                    "rating": s.label,
                    "worksheet": label,
                    "agree": int(s.label == label),
                }
            )
    return results


def study(bank, source, out):
    train, lessons, excluded = read(bank, source)
    print("Excluded", excluded, flush=True)
    estimates = estimate(train, lessons)
    out.mkdir(parents=True, exist_ok=True)
    sessions = [s for row in lessons for s in row]
    save(out / "T2_labels.csv", audit(lessons))
    counts = []
    for tag, rows in (("train", train), ("bank", sessions)):
        counts.append(
            dict(
                split=tag,
                questions=len({s.key for s in rows}),
                sessions=len(rows),
                turns=sum(len(s.turns) for s in rows),
                excluded=excluded[tag],
                **Counter(s.label for s in rows),
            )
        )
    save(out / "T2_counts.csv", counts)
    final = []
    matched = []
    book = defaultdict(list)
    monitor = []
    for j, group in enumerate(lessons):
        n = len(group)
        total = sum(len(s.turns) for s in group)
        differing = len({s.label for s in group}) > 1
        monitor.append(
            {
                "problem": j,
                "sessions": n,
                "turns": total,
                "conflicting": int(differing),
                "fixed": max(Counter(s.label for s in group).values()),
            }
        )
        for mode in (*MODES, "serial", "round", "once"):
            outcomes = []
            # Every session gets every starting position, without metadata tie-breaks.
            for z in range(n):
                order = group[z:] + group[:z]
                env, shifts = play(order, mode, estimates)
                if env.clock != total:
                    raise ValueError("Inconsistent workload")

                def measure(t, env=env, order=order, n=n):
                    logged = env.score(t)
                    correct = sum(y for i, y in logged)
                    identical = sum(
                        estimates["full"][1][id(order[i])] == order[i].label
                        for i, _ in logged
                    )
                    return np.array([len(logged), correct, identical]) / n

                cuts = {str(t): measure(t) for t in BUDGETS}
                cuts["end"] = measure(total)
                cuts["area"] = np.mean(
                    [measure(t) for t in range(n, total + 1)], axis=0
                )
                outcomes.append((cuts, shifts))
            for tick in outcomes[0][0]:
                v = np.mean([x[tick] for x, _ in outcomes], axis=0)
                book[tick, mode].append([*v, np.mean([s for _, s in outcomes])])
        for i, s in enumerate(group):
            row = {"problem": j, "session": i, "reference": s.label}
            for mode in MODES:
                row[mode] = estimates[mode][1][id(s)]
            final.append(row)
    for (tick, mode), xs in book.items():
        base = np.array(book[tick, "full"])
        x = np.array(xs)
        for field, k in (("completed", 0), ("correct", 1), ("same_router", 2)):
            matched.append(
                dict(
                    cutoff=tick,
                    mode=mode,
                    metric=field,
                    questions=len(x),
                    average=x[:, k].mean(),
                    switches=x[:, 3].sum(),
                    **paired(base[:, k], x[:, k]),
                )
            )
    save(out / "T2_assignments.csv", final)
    save(out / "T2_lessons.csv", monitor)
    save(out / "T2_plans.csv", matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
