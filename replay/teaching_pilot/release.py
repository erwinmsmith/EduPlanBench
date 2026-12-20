"""Irreversible early handoff using only the prefix of one actual tutoring record."""

import argparse
from collections import Counter
from pathlib import Path

from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from construct_audit.dialogue import save

from .branch_tutor import state_graph
from .handoff import COLUMNS, features, read
from .revision_tutor import annotations, landmarks


def readiness(goal):
    if ("close", "") in goal:
        return "independent"
    if ("transfer", "") in goal:
        return "transfer"
    return "continue"


class Consultation:
    """Ask for the next logged exchange, or end with a binding disposition."""

    def __init__(self, s, targets):
        if len(s.turns) != len(targets) or not targets:
            raise ValueError("Unaligned record")
        self._session = s
        self._targets = tuple(targets)
        self.depth = 1
        self.final = None

    def observe(self):
        if self.final is not None:
            return None
        s = self._session
        return (
            s.question,
            s.draft,
            s.target,
            s.turns[: self.depth],
            self.depth == len(s.turns),
        )

    def act(self, action):
        if self.final is not None:
            raise RuntimeError("Already handed off")
        if action not in ("continue", "independent", "transfer"):
            raise ValueError("Unknown move")
        if action == "continue" and self.depth < len(self._session.turns):
            self.depth += 1
        else:
            # At exhaustion, continued support means referral for further repair.
            self.final = action

    def score(self):
        if self.final is None:
            raise RuntimeError("No live score")
        current = self._targets[self.depth - 1]
        return {
            "turns": self.depth,
            "independent": int(current == self.final == "independent"),
            "false_release": int(
                self.final == "independent" and current != "independent"
            ),
            "correct": int(current == self.final),
            "early": int(self.depth < len(self._targets)),
        }


def study(bank, source, out):
    _, groups, _ = read(bank, source)
    sessions = []
    for j, (case, spec) in enumerate(annotations()):
        group = groups[j]
        if not group[0].key.startswith(case["unit"]):
            raise ValueError("Changed bank order")
        state_graph([s.turns for s in group], case, spec)
        marks = dict(landmarks(case, spec))
        for i, s in enumerate(group):
            labels = tuple(readiness(marks[i, n]) for n in range(len(s.turns)))
            sessions.append((j, i, s, labels, int("assumption" in case)))
    rows = []
    for j in sorted({v[0] for v in sessions}):
        examples = [
            (features(s, k + 1), a)
            for r, _, s, ys, _ in sessions
            if r != j
            for k, a in enumerate(ys)
        ]
        cols = []
        enc = []
        for i, x in enumerate(zip(*(v[0] for v in examples), strict=True)):
            v = DictVectorizer() if i < 4 else TfidfVectorizer()
            cols.append(v.fit_transform(x))
            enc.append(v)
        classifiers = {}
        for key, ids in COLUMNS.items():
            x = hstack([cols[k] for k in ids], format="csr")
            classifiers[key] = LogisticRegression(max_iter=1000).fit(
                x, [a for _, a in examples]
            )
        for r, i, s, labels, caveat in sessions:
            if r != j:
                continue
            xs = [features(s, k + 1) for k in range(len(labels))]
            matrix = [
                v.transform(col)
                for v, col in zip(enc, zip(*xs, strict=True), strict=True)
            ]
            actions = {
                k: classifiers[k].predict(
                    hstack([matrix[t] for t in ids], format="csr")
                )
                for k, ids in COLUMNS.items()
            }
            actions["number_stop"] = [
                "continue"
                if not x[2]["learner_now"]
                else "transfer"
                if x[1]["teacher_ever"]
                else "independent"
                for x in xs
            ]
            actions["worksheet"] = labels
            actions["end_only"] = ["continue"] * (len(labels) - 1) + [labels[-1]]
            for mode, moves in actions.items():
                env = Consultation(s, labels)
                while env.observe() is not None:
                    env.act(moves[env.depth - 1])
                rows.append(
                    dict(
                        problem=j,
                        session=i,
                        assumption=caveat,
                        method=mode,
                        **env.score(),
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_release.csv", rows)
    for m in dict.fromkeys(r["method"] for r in rows):
        total = Counter()
        for r in rows:
            if r["method"] == m:
                total.update(
                    {
                        k: r[k]
                        for k in (
                            "correct",
                            "early",
                            "turns",
                            "independent",
                            "false_release",
                        )
                    }
                )
        print(m, dict(total))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
