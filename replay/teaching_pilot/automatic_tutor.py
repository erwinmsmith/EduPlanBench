"""Construct follow-up activities from observed work, without historic annotation files."""

from collections import Counter

from .calculations import Calculation, Slot, equations, evaluate, leaves, replace
from .linked_practice import Card, active, ancestors
from .repair_stream import match


def infer_arithmetic(lesson, eq):
    """Number-only policy. It sees the ordered operands and reported value of
    each calculation. Recover an operator only from arithmetic or the reference."""
    xs = tuple(leaves(eq.tree))
    if len(xs) == 2:
        a, b = xs
        valid = [
            op
            for op in ("+", "-", "*", "/")
            if not (op == "/" and b == 0) and evaluate((op, a, b)) == eq.stated
        ]
        if len(valid) == 1:
            return Calculation((valid[0], a, b), eq.stated, "")
    original = lesson.run()
    candidates = []
    for node in lesson.nodes:
        tree = replace(node.tree, {Slot(j): v for j, v in enumerate(original)})
        if Counter(leaves(tree)) == Counter(xs):
            candidates.append(tree)
    if len(candidates) == 1:
        return Calculation(candidates[0], eq.stated, "")
    return None


def routes(lesson):
    paths = {k: [] for k in ancestors(lesson)}
    paths[lesson.final].append((lesson.final,))
    for q in sorted(paths, reverse=True):
        for p in lesson.parents[q]:
            paths[p].extend((p, *path) for path in paths[q])
    return [path for rows in paths.values() for path in rows if len(path) > 1]


def build_plan(lesson, paths, archive, pages, available):
    """Prefer a path carrying a learner repair through to the final answer.
    Branches already assigned remain available when constructing the continuation.
    """
    live = active(lesson, pages)
    candidates = []
    for path in paths:
        jobs = []
        repaired = grounded = 0
        if path[0] not in archive and path[0] not in live:
            continue
        for i, k in enumerate(path):
            ev = archive.get(k)
            old = pages.get(k) if k in live else None
            if ev and (
                not old
                or old.kind == "apply"
                or (old.kind == "reuse" and ev.kind != "reuse")
            ):
                new = Card.from_work(ev)
            elif old:
                new = old
            elif i:
                new = Card(k, "apply", parent=path[i - 1])
            else:
                break
            if new != old:
                jobs.append(new)
            if new.source:
                repaired += new.kind != "reuse"
                grounded += 1
        else:
            if not jobs:
                continue
            # Deadline is the number of remaining responses, not a fitted budget.
            rank = (len(jobs) <= available, repaired, grounded, -len(jobs))
            candidates.append((rank, jobs))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    # A single isolated computation still warrants a targeted response.
    for k in ancestors(lesson):
        if k in archive and k not in live:
            return [Card.from_work(archive[k])]
    return []


class Tutor:
    def __init__(self, lesson, draft, mode):
        if mode not in ("history", "current", "numbers", "fixed"):
            raise ValueError(mode)
        self.lesson = lesson
        self.paths = routes(lesson)
        self.mode = mode
        self.archive = {}
        self.examples = {}
        self.done = set()
        self.prepared = {}
        self.history = {}
        self.read(0, draft)
        self.initial = self.archive.copy(), self.history.copy(), self.examples.copy()
        self.fixed = None

    def read(self, t, text):
        for n, eq in enumerate(equations(text)):
            if self.mode == "numbers":
                eq = infer_arithmetic(self.lesson, eq)
                if eq is None:
                    continue
            e = match(self.lesson, eq, (t, n), self.history)
            if not e:
                continue
            if e.step in ancestors(self.lesson):
                self.examples[e.at] = e
            self.history[e.step] = e
            if e.step not in self.archive or e.kind != "reuse":
                self.archive[e.step] = e

    def choose(self, view):
        if self.mode == "current":
            self.archive, self.history, self.examples = [dict(v) for v in self.initial]
            # The short-memory instructor can still consult work already printed.
            for page in view["pages"].values():
                if page.source in self.prepared:
                    ev = self.prepared[page.source]
                    self.examples[ev.at] = ev
                    self.history[ev.step] = ev
                    self.archive[ev.step] = ev
        self.read(view["t"], view["submission"])
        from .revision_pair import choose, signature

        if self.mode != "fixed":
            pair = choose(self.lesson, self.examples, view["t"], self.done)
            if pair:
                x, y = [self.examples[p.source] for p in (pair.earlier, pair.later)]
                self.done.add((signature(x), signature(y)))
                self.prepared = {e.at: e for e in (x, y)} | {
                    v.source: self.prepared[v.source]
                    for v in view["pages"].values()
                    if v.source in self.prepared
                }
                return pair
        if self.mode == "fixed":
            if self.fixed is None:
                self.fixed = build_plan(
                    self.lesson,
                    self.paths,
                    self.archive,
                    view["pages"],
                    view["remaining"] + 1,
                )
            return self.fixed.pop(0) if self.fixed else None
        plan = build_plan(
            self.lesson, self.paths, self.archive, view["pages"], view["remaining"] + 1
        )
        if plan and plan[0].source:
            pos = plan[0].source
            self.prepared[pos] = self.examples[pos]
        return plan[0] if plan else None
